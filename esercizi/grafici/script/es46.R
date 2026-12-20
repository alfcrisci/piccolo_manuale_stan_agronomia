# Esercizio 46: la mappa dell'NNI con un solo sensore, confrontata con la fusione dei tre.
# Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
suppressPackageStartupMessages({library(cmdstanr); library(posterior)})
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)
letture <- read.csv("dati/46_sensori.csv")
celle <- unique(letture[, c("cella", "x_m", "y_m")])

# fusione dei tre sensori (capitolo 46)
fit3 <- cmdstan_model("stan/46_fusione_sensori.stan")$sample(
  data = list(C = 100, S = 3, M = nrow(letture), cella = letture$cella, sensore = letture$sensore,
              lettura = letture$nni_letto, sigma_rif = 0.035),
  chains = 4, parallel_chains = 4, seed = 123, refresh = 0)
nni3 <- fit3$draws("nni", format = "matrix")

m1 <- cmdstan_model("esercizi/stan/es46_un_sensore.stan")
un_sensore <- function(s) {
  l <- letture[letture$sensore == s, ]
  f <- m1$sample(data = list(C = nrow(l), lettura = l$nni_letto, sigma_dich = 0.035),
                 chains = 4, parallel_chains = 4, seed = 123, refresh = 0)
  sm <- f$summary(c("mu", "tau", "sigma")); d <- f$diagnostic_summary(quiet = TRUE)
  cat("sensore", s, "- divergenze:", sum(d$num_divergent), " R-hat max:", round(max(sm$rhat), 4),
      " ESS bulk min:", round(min(sm$ess_bulk)), " ESS tail min:", round(min(sm$ess_tail)), "\n")
  print(f$summary(c("mu", "tau", "sigma")))
  list(celle = l$cella, nni = f$draws("nni", format = "matrix"))
}
s1 <- un_sensore(1); s3 <- un_sensore(3)

confronta <- function(nni, idx, nome) {
  p <- colMeans(nni < 0.80); p_rif <- colMeans(nni3[, idx] < 0.80)
  data.frame(scenario = nome, celle = length(idx),
             sd_cella = mean(apply(nni, 2, sd)),
             incerte = mean(p > 0.1 & p < 0.9) * 100, sicure_sotto = sum(p > 0.9),
             cambiano_classe = sum((colMeans(nni) < 0.80) != (colMeans(nni3[, idx]) < 0.80)),
             spostamento_medio = mean(colMeans(nni) - colMeans(nni3[, idx])))
}
p3 <- colMeans(nni3 < 0.80)
ris <- rbind(
  data.frame(scenario = "Tre sensori", celle = 100, sd_cella = mean(apply(nni3, 2, sd)),
             incerte = mean(p3 > 0.1 & p3 < 0.9) * 100, sicure_sotto = sum(p3 > 0.9), cambiano_classe = 0, spostamento_medio = 0),
  confronta(s1$nni, s1$celle, "Solo sensore 1"),
  confronta(s3$nni, s3$celle, "Solo sensore 3"))
print(ris, digits = 3)
cat("celle sicure sotto con la fusione, tra le 70 lette dal sensore 3:", sum(p3[match(s3$celle, celle$cella)] > 0.9), "\n")

# grafico: P(NNI < 0,80) per cella nei tre scenari, small multiples su mappa
mk <- function(nni, idx, nome) data.frame(scenario = nome, celle[match(idx, celle$cella), ],
                                          p = colMeans(nni < 0.80))
dd <- rbind(mk(nni3, celle$cella, "Tre sensori"), mk(s1$nni, s1$celle, "Solo sensore 1"),
            mk(s3$nni, s3$celle, "Solo sensore 3 (trattato come tarato)"))
dd$scenario <- factor(dd$scenario, levels = unique(dd$scenario))
dd$classe <- cut(dd$p, c(-0.01, 0.1, 0.9, 1), labels = c("sopra", "incerta", "sotto"))
p <- ggplot(dd, aes(x_m, y_m)) +
  geom_tile(aes(fill = classe), width = 50, height = 40, colour = "#fffff8", linewidth = 0.3) +
  scale_fill_manual(values = c(sopra = "#f2efe6", incerta = "grey60", sotto = col_accento)) +
  facet_wrap(~ scenario) + coord_equal(expand = FALSE) +
  scale_x_continuous(breaks = c(0, 200, 400)) +
  labs(x = "x (m)", y = "y (m)",
       title = "Con un solo sensore le celle sicuramente carenti scendono da 17 a 10 (sensore 1) o a 5 (sensore 3)",
       caption = "Rosso: P(NNI < 0,80) > 0,9. Grigio: incerta (tra 0,1 e 0,9). Chiaro: P < 0,1. Bianco: cella senza lettura.") +
  tema_manuale(9)
salva_grafico(p, "esercizi/grafici/es46.png", width = 18, height = 7.5)
