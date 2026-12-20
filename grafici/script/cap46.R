# Grafico del capitolo 46: NNI stimato dal modello contro la media semplice delle letture.
# Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)
suppressPackageStartupMessages({library(cmdstanr); library(posterior)})
letture <- read.csv("dati/46_sensori.csv")
dati_stan <- list(C = 100, S = 3, M = nrow(letture), cella = letture$cella,
                  sensore = letture$sensore, lettura = letture$nni_letto, sigma_rif = 0.035)
fit <- cmdstan_model("stan/46_fusione_sensori.stan")$sample(
  data = dati_stan, chains = 4, parallel_chains = 4, seed = 123, refresh = 0)
s <- fit$summary(c("mu", "tau", "d", "k", "sigma", "nni"))
cat("R-hat max:", max(s$rhat), " ESS bulk min:", min(s$ess_bulk), " ESS tail min:", min(s$ess_tail), "\n")

nni <- fit$draws("nni", format = "matrix")
celle <- unique(letture[, c("cella", "x_m", "y_m")])
celle$stima <- colMeans(nni)
celle$q025 <- apply(nni, 2, quantile, 0.025); celle$q975 <- apply(nni, 2, quantile, 0.975)
celle$q25 <- apply(nni, 2, quantile, 0.25);   celle$q75 <- apply(nni, 2, quantile, 0.75)
celle$media_semplice <- as.vector(tapply(letture$nni_letto, letture$cella, mean))
celle$n_letture <- as.vector(table(letture$cella))
celle$pannello <- ifelse(celle$n_letture == 3, "Tre letture (sensori 1, 2 e 3)",
                         "Due letture (manca il sensore 3)")
celle$pannello <- factor(celle$pannello, levels = c("Tre letture (sensori 1, 2 e 3)", "Due letture (manca il sensore 3)"))
celle$cambia <- (celle$media_semplice < 0.80) != (celle$stima < 0.80)

p <- ggplot(celle, aes(media_semplice, stima)) +
  geom_abline(slope = 1, intercept = 0, colour = "grey70", linewidth = 0.3) +
  geom_hline(yintercept = 0.80, colour = "grey80", linewidth = 0.3, linetype = 2) +
  geom_vline(xintercept = 0.80, colour = "grey80", linewidth = 0.3, linetype = 2) +
  geom_linerange(aes(ymin = q025, ymax = q975), colour = "grey70", linewidth = 0.25) +
  geom_linerange(aes(ymin = q25, ymax = q75), colour = "grey40", linewidth = 0.7) +
  geom_point(aes(colour = cambia), size = 1.2) +
  scale_colour_manual(values = c(`FALSE` = col_dati, `TRUE` = col_accento)) +
  facet_wrap(~ pannello) +
  geom_text(data = data.frame(pannello = levels(celle$pannello)[1], x = 0.66, y = 0.95,
                              etichetta = "in rosso: celle che cambiano classe\nrispetto alla soglia NNI = 0,80"),
            aes(x, y, label = etichetta), hjust = 0, size = 2.6, colour = col_accento, family = "serif") +
  scale_x_continuous(labels = virgola) + scale_y_continuous(labels = virgola) +
  labs(x = "Media semplice delle letture (NNI)", y = "NNI stimato dal modello",
       title = "Il modello corregge lo scostamento del sensore 3 e avvicina alla media le celle estreme") +
  coord_equal() + tema_manuale()
salva_grafico(p, "grafici/cap46.png", width = 16, height = 9.5)
