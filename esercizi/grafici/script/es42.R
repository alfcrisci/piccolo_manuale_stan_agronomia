# Grafico dell'esercizio 42: regione di convenienza di VR rispetto a FR al variare del prezzo
# della granella e del costo operativo di VR. Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)
suppressPackageStartupMessages({library(cmdstanr); library(posterior)})

dat <- read.csv("dati/42_margine.csv")
eco <- read.csv("dati/42_parametri_economici.csv")
dat$trattamento <- factor(dat$trattamento, levels = eco$trattamento)
dati_stan <- list(N = nrow(dat), K = 3, B = 6, y = dat$resa_t_ha,
                  tratt = as.integer(dat$trattamento), blocco = dat$blocco,
                  prezzo = 260, sd_log_prezzo = 0.18, costo_N = 1.20,
                  dose_N = eco$dose_N_kg_ha, costo_oper = eco$costo_oper_eur_ha,
                  soglia_margine = 1000)
mod <- cmdstan_model("stan/42_decisione_economica.stan")
fit <- mod$sample(data = dati_stan, chains = 4, parallel_chains = 4, seed = 123, refresh = 0)

# differenza di resa VR - FR, campioni a posteriori
mu <- fit$draws("mu", format = "matrix")
d_resa <- mu[, 2] - mu[, 1]
cat("E[resa VR - FR]:", mean(d_resa), "\n")

# margine medio VR - FR = P * d_resa + C_N * (N_FR - N_VR) - (oper_VR - oper_FR)
griglia <- expand.grid(prezzo = seq(150, 600, by = 5), oper_VR = seq(10, 80, by = 1))
dM <- function(P, op) P * d_resa + 1.20 * (180 - 125) - (op - 12)
griglia$E_dM <- mapply(\(P, op) mean(dM(P, op)), griglia$prezzo, griglia$oper_VR)
griglia$P_VR <- mapply(\(P, op) mean(dM(P, op) > 0), griglia$prezzo, griglia$oper_VR)

# soglie lungo le due sezioni del problema
sez_P <- subset(griglia, oper_VR == 35)
sez_C <- subset(griglia, prezzo == 260)
cat("prezzo di pareggio (oper VR 35):", sez_P$prezzo[which.min(abs(sez_P$E_dM))], "\n")
cat("costo oper. VR di pareggio (P 260):", sez_C$oper_VR[which.min(abs(sez_C$E_dM))], "\n")
print(subset(griglia, (prezzo %in% c(200, 260, 400, 600)) & oper_VR %in% c(20, 35, 50, 65)))
# verifica con generate_quantities: stesso risultato senza ricampionare
gq <- mod$generate_quantities(fit, data = modifyList(dati_stan, list(prezzo = 400)), seed = 123)
Mm <- gq$draws("margine_medio", format = "matrix")
cat("verifica P = 400, oper 35:", mean(Mm[, 2] - Mm[, 1]), mean(dM(400, 35)), "\n")

p <- ggplot(griglia, aes(prezzo, oper_VR)) +
  geom_raster(aes(fill = E_dM > 0), alpha = 0.18) +
  scale_fill_manual(values = c(`TRUE` = col_tratt[["VR"]], `FALSE` = col_tratt[["FR"]])) +
  geom_contour(aes(z = P_VR), breaks = c(0.5, 0.75, 0.9), colour = col_dati, linewidth = 0.3) +
  annotate("point", x = 260, y = 35, colour = col_accento, size = 2) +
  annotate("text", x = 266, y = 33, label = "prezzi del manuale", hjust = 0, vjust = 1,
           size = 2.7, family = "serif", colour = col_accento) +
  annotate("text", x = 420, y = 18, label = "conviene VR", hjust = 0, size = 3.4,
           family = "serif", colour = col_tratt[["VR"]], fontface = "bold") +
  annotate("text", x = 580, y = 76, label = "conviene FR", hjust = 1, size = 3.4,
           family = "serif", colour = col_tratt[["FR"]], fontface = "bold") +
  scale_x_continuous(labels = virgola, expand = c(0, 0)) +
  scale_y_continuous(labels = virgola, expand = c(0, 0)) +
  labs(x = "Prezzo della granella (\u20ac/t)", y = "Costo operativo di VR (\u20ac/ha)",
       title = "A 260 \u20ac/t VR conviene finch\u00e9 i suoi costi operativi restano sotto 57 \u20ac/ha",
       subtitle = "Curve: probabilit\u00e0 che il margine medio di VR superi quello di FR") +
  tema_manuale()
# etichette dirette delle curve di livello, sul bordo sinistro (prezzo 150 EUR/t)
sx <- subset(griglia, prezzo == 150)
etich <- data.frame(livello = c(0.5, 0.75, 0.9))
etich$y <- sapply(etich$livello, \(l) approx(sx$P_VR, sx$oper_VR, xout = l, ties = mean)$y)
p <- p + geom_text(data = etich, aes(x = 152, y = y, label = virgola(livello)), inherit.aes = FALSE,
                   hjust = 0, vjust = -0.3, size = 2.5, family = "serif", colour = col_dati)
salva_grafico(p, "esercizi/grafici/es42.png", width = 16, height = 10)
