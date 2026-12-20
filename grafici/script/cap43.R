# Capitolo 43 - Grafico: VR - FR al variare dello scenario MNAR (gamma1), con il riferimento MAR.
# Eseguire dalla cartella del progetto.
library(cmdstanr); library(posterior)
source("R/stile_grafici.R")

dat <- read.csv("dati/43_dati_mancanti.csv")
dat$trattamento <- factor(dat$trattamento, levels = c("FR", "VR", "ZR"))
racc <- subset(dat, osservata == 1)

fit_mar <- cmdstan_model("stan/43_dati_mancanti_mar.stan")$sample(
  data = list(N = nrow(racc), B = 30, K = 3, tratt = as.integer(racc$trattamento),
              blocco = racc$blocco, resa = racc$resa_t_ha),
  chains = 4, parallel_chains = 4, seed = 123, refresh = 0)

mod <- cmdstan_model("stan/43_dati_mancanti.stan")
base <- list(N = nrow(dat), B = 30, K = 3, tratt = as.integer(dat$trattamento),
             blocco = dat$blocco, oss = dat$osservata,
             resa = ifelse(dat$osservata == 1, dat$resa_t_ha, 0))
scenari <- c(-1.5, -0.75, 0, 0.75, 1.5)

riassumi <- function(x, etichetta, g) {
  data.frame(scenario = etichetta, gamma1 = g, med = median(x),
             q25 = quantile(x, 0.25), q75 = quantile(x, 0.75),
             q025 = quantile(x, 0.025), q975 = quantile(x, 0.975), p_pos = mean(x > 0))
}
tab <- riassumi(as.numeric(fit_mar$draws("VR_FR", format = "matrix")), "MAR", NA)
for (g in scenari) {
  f <- mod$sample(data = c(base, gamma1 = g), chains = 4, parallel_chains = 4, seed = 123,
                  refresh = 0, adapt_delta = 0.99, iter_sampling = 2000)
  tab <- rbind(tab, riassumi(as.numeric(f$draws("VR_FR", format = "matrix")),
                             "MNAR", g))
}
print(tab, digits = 3)
verita <- with(dat, mean(verifica_resa_t_ha[trattamento == "VR"]) -
                    mean(verifica_resa_t_ha[trattamento == "FR"]))

mnar <- subset(tab, scenario == "MNAR")
mar  <- subset(tab, scenario == "MAR")
p <- ggplot(mnar, aes(x = gamma1)) +
  geom_hline(yintercept = 0, colour = "grey70", linewidth = 0.3) +
  geom_hline(yintercept = verita, colour = col_accento, linewidth = 0.3, linetype = "dashed") +
  annotate("text", x = -1.3, y = verita + 0.05, label = "valore di generazione",
           colour = col_accento, family = "serif", size = 3, hjust = 0) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = mar$q25, ymax = mar$q75,
           fill = "grey85", alpha = 0.5) +
  annotate("text", x = 0.375, y = mar$q75 - 0.03, label = "solo parcelle\nraccolte (MAR)\nintervallo 50%",
           colour = "grey40", family = "serif", size = 2.8, hjust = 0.5, vjust = 1) +
  geom_segment(aes(xend = gamma1, y = q025, yend = q975), colour = col_dati, linewidth = 0.3) +
  geom_segment(aes(xend = gamma1, y = q25, yend = q75), colour = col_dati, linewidth = 1.2) +
  geom_point(aes(y = med), colour = col_dati, size = 1.8) +
  annotate("text", x = -1.5, y = -0.75, label = "si perdono\nle rese alte",
           family = "serif", size = 2.8, colour = "grey35") +
  annotate("text", x = 1.5, y = -0.75, label = "si perdono\nle rese basse",
           family = "serif", size = 2.8, colour = "grey35") +
  scale_x_continuous(breaks = scenari, labels = c("-1,5", "-0,75", "0", "0,75", "1,5"),
                     expand = expansion(add = 0.35)) +
  scale_y_continuous(labels = function(x) format(x, decimal.mark = ",")) +
  labs(title = "VR - FR cambia segno con un'ipotesi che i dati non possono verificare",
       x = expression(gamma[1] ~ "fissato (log-odds di raccolta per 1 t/ha)"),
       y = "VR - FR (t/ha)") +
  tema_manuale()
salva_grafico(p, "grafici/cap43.png")
