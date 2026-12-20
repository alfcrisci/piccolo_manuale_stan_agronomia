# Esercizio 47: la dose VR con tre prezzi della granella; dose di massima resa per zona (caso
# aggiuntivo) e blocchi annidati contro incrociati. Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
suppressPackageStartupMessages({library(cmdstanr); library(posterior); library(loo)})
prove <- read.csv("dati/47_prove_dose.csv")
dati <- list(N = nrow(prove), Z = 4, B = 4, zona = prove$zona, blocco = prove$blocco,
             n100 = prove$n_kg_ha / 100, y = prove$resa_t_ha)
fit <- cmdstan_model("stan/47_dose_variabile.stan")$sample(
  data = dati, chains = 4, parallel_chains = 4, seed = 123, refresh = 0, adapt_delta = 0.99)
a <- fit$draws("a", format = "matrix"); b <- fit$draws("b", format = "matrix")
g <- fit$draws("g", format = "matrix")

# --- esercizio: tre prezzi della granella ---
scenario <- function(P, CN = 1.20, dosi = seq(0, 200, by = 10)) {
  margine <- array(NA, c(nrow(a), 4, length(dosi)))
  for (z in 1:4) for (j in seq_along(dosi)) {
    n <- dosi[j] / 100
    margine[, z, j] <- P * (a[, z] + b[, z] * n - g[, z] * n^2) - CN * dosi[j]
  }
  atteso <- apply(margine, c(2, 3), mean)
  dose_vr <- dosi[apply(atteso, 1, which.max)]
  dose_unif <- dosi[which.max(colMeans(atteso))]
  guadagno <- rowMeans(sapply(1:4, function(z)
    margine[, z, dosi == dose_vr[z]] - margine[, z, dosi == dose_unif]))
  data.frame(P = P, zona = 1:4, dose_vr = dose_vr, dose_unif = dose_unif,
             guadagno = mean(guadagno), p_pos = mean(guadagno > 0), p_23 = mean(guadagno > 23))
}
sc <- do.call(rbind, lapply(c(200, 260, 350), scenario))
print(sc)

# --- aggiuntivo: dose di massima resa per zona ---
print(fit$summary("n_max_resa", median, ~quantile(.x, c(0.05, 0.25, 0.75, 0.95))))
nm <- fit$draws("n_max_resa", format = "matrix")
print(c(P_zona4_oltre_zona1 = mean(nm[, 4] > nm[, 1])))

# --- blocchi annidati (capitolo) contro blocchi incrociati ---
fit_x <- cmdstan_model("esercizi/stan/es47_blocchi_incrociati.stan")$sample(
  data = dati, chains = 4, parallel_chains = 4, seed = 123, refresh = 0, adapt_delta = 0.99)
for (f in list(fit, fit_x)) {
  d <- f$diagnostic_summary(quiet = TRUE)
  s <- f$summary(setdiff(f$metadata()$stan_variables, c("lp__", "log_lik")))
  cat("divergenze:", sum(d$num_divergent), " R-hat max:", round(max(s$rhat, na.rm = TRUE), 4),
      " ESS bulk min:", round(min(s$ess_bulk, na.rm = TRUE)), "\n")
}
print(fit$summary(c("tau_blocco", "sigma", "tau_b", "tau_g")))
print(fit_x$summary(c("tau_blocco", "sigma", "tau_b", "tau_g")))
print(loo_compare(list(annidati = fit$loo(), incrociati = fit_x$loo())))

# --- grafico: dose di massima resa (intervalli) e dose economica ai tre prezzi ---
q <- data.frame(zona = factor(paste("Zona", 1:4), levels = paste("Zona", 4:1)),
                q05 = apply(nm, 2, quantile, 0.05), q25 = apply(nm, 2, quantile, 0.25),
                q50 = apply(nm, 2, median), q75 = apply(nm, 2, quantile, 0.75), q95 = apply(nm, 2, quantile, 0.95))
sc$zona_f <- factor(paste("Zona", sc$zona), levels = paste("Zona", 4:1))
p <- ggplot(q, aes(y = zona)) +
  geom_segment(aes(x = q05, xend = q95, yend = zona), colour = "grey60", linewidth = 0.4) +
  geom_segment(aes(x = q25, xend = q75, yend = zona), colour = "grey30", linewidth = 1.4) +
  geom_point(aes(x = q50), colour = "grey15", size = 1.6) +
  geom_point(data = sc, aes(x = dose_vr, y = zona_f), colour = col_accento, shape = 124, size = 4) +
  geom_text(data = sc[sc$zona == 4, ], aes(x = dose_vr, y = zona_f, label = paste0(P, " €/t")),
            colour = col_accento, nudge_y = 0.35, size = 2.6, family = "serif") +
  annotate("text", x = 200, y = 0.55, label = "grigio: dose di massima resa (50% e 90%)",
           size = 2.6, colour = "grey30", family = "serif", hjust = 1) +
  scale_x_continuous(limits = c(95, 200), breaks = seq(100, 200, 20)) +
  labs(x = "Dose di azoto (kg/ha)", y = NULL,
       title = "A tutti e tre i prezzi la dose economica resta 20–40 kg/ha sotto quella di massima resa") +
  tema_manuale()
salva_grafico(p, "esercizi/grafici/es47.png", width = 16, height = 8)
