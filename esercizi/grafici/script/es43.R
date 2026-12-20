# Esercizio 43 - Analisi delta (pattern-mixture): VR - FR al variare di delta.
# Eseguire dalla cartella del progetto.
library(cmdstanr); library(posterior)
source("R/stile_grafici.R")

dat <- read.csv("dati/43_dati_mancanti.csv")
dat$trattamento <- factor(dat$trattamento, levels = c("FR", "VR", "ZR"))
racc  <- subset(dat, osservata == 1)
perse <- subset(dat, osservata == 0)
griglia <- seq(-1.5, 1.5, by = 0.25)
fit_d <- cmdstan_model("esercizi/stan/es43_delta.stan")$sample(
  data = list(N = nrow(racc), B = 30, K = 3, tratt = as.integer(racc$trattamento),
              blocco = racc$blocco, resa = racc$resa_t_ha,
              M = nrow(perse), tratt_mis = as.integer(perse$trattamento),
              blocco_mis = perse$blocco, D = length(griglia), delta = griglia),
  chains = 4, parallel_chains = 4, seed = 123, refresh = 0, adapt_delta = 0.99)
print(fit_d$diagnostic_summary())
sm <- fit_d$summary(c("mu", "sigma", "s_blocco"))
cat("R-hat max:", max(sm$rhat), "ESS min:", min(sm$ess_bulk), "\n")
s <- fit_d$summary("VR_FR_delta", med = median,
                   ~quantile(.x, c(0.025, 0.25, 0.75, 0.975)), p_pos = ~mean(.x > 0))
names(s) <- c("variabile", "med", "q025", "q25", "q75", "q975", "p_pos")
s$delta <- griglia
print(as.data.frame(s), digits = 3)
delta_zero <- approx(s$med, griglia, xout = 0)$y
cat("delta che annulla la mediana di VR - FR:", round(delta_zero, 2), "t/ha\n")

p <- ggplot(s, aes(x = delta)) +
  geom_hline(yintercept = 0, colour = "grey70", linewidth = 0.3) +
  geom_segment(aes(xend = delta, y = q025, yend = q975), colour = col_dati, linewidth = 0.3) +
  geom_segment(aes(xend = delta, y = q25, yend = q75), colour = col_dati, linewidth = 1.2) +
  geom_point(aes(y = med), colour = col_dati, size = 1.5) +
  annotate("point", x = delta_zero, y = 0, colour = col_accento, size = 2.2) +
  annotate("text", x = delta_zero - 0.08, y = 0,
           label = paste0("delta = ", format(round(delta_zero, 2), decimal.mark = ","), " t/ha"),
           colour = col_accento, family = "serif", size = 3, hjust = 1, vjust = 1.6) +
  scale_x_continuous(labels = function(x) format(x, decimal.mark = ",")) +
  scale_y_continuous(labels = function(x) format(x, decimal.mark = ",")) +
  labs(title = "Basta che le parcelle perse rendano 0,7 t/ha in più del previsto per annullare VR - FR",
       x = "delta: spostamento ipotizzato delle rese perse (t/ha)", y = "VR - FR (t/ha)") +
  tema_manuale()
salva_grafico(p, "esercizi/grafici/es43.png")
