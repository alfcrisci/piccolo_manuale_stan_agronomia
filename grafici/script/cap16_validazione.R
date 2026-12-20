# Grafico del capitolo 16 (sezione 5): errore assoluto medio di M0 e M1 per unita' esclusa
# e PIT della validazione incrociata per gruppi. Eseguire dalla cartella del progetto
# (rifà 2 + 16 fit, alcuni minuti).
source("R/stile_grafici.R")
suppressPackageStartupMessages({library(cmdstanr); library(posterior); library(loo);
  library(patchwork)})
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)

dat <- read.csv("dati/16_frumento_multiambiente.csv")
dat$tratt <- match(dat$trattamento, c("FR", "VR", "ZR"))
dat$id_anno <- dat$anno - 2020
stima <- subset(dat, insieme == "addestramento")
verifica <- subset(dat, insieme != "addestramento")
m16 <- cmdstan_model("stan/16_validazione_gruppi.stan")
prepara <- function(st, ve, con_cov) {
  cs <- mean(st$indice_suolo); ca <- mean(st$indice_idrico)
  list(N = nrow(st), S = 5, A = 5, tratt = st$tratt, sito = st$sito, anno = st$id_anno,
       suolo = st$indice_suolo - cs, acqua = st$indice_idrico - ca, y = st$resa_t_ha,
       con_cov = con_cov, N_t = nrow(ve), tratt_t = ve$tratt, sito_t = ve$sito,
       anno_t = ve$id_anno, suolo_t = ve$indice_suolo - cs, acqua_t = ve$indice_idrico - ca,
       y_t = ve$resa_t_ha)
}
adatta <- function(st, ve, con_cov)
  m16$sample(data = prepara(st, ve, con_cov), chains = 4, parallel_chains = 4,
             seed = 123, refresh = 0, adapt_delta = 0.999, max_treedepth = 12,
             show_messages = FALSE)
valuta <- function(fit, ve) {
  yr <- fit$draws("y_rep_t", format = "matrix")
  data.frame(err = abs(colMeans(yr) - ve$resa_t_ha),
             pit = colMeans(sweep(yr, 2, ve$resa_t_ha, "<=")))
}
fit0 <- adatta(stima, verifica, 0); fit1 <- adatta(stima, verifica, 1)
nomi <- c(nuova_annata = "nuova annata 2025", nuovo_sito = "nuovo sito 5",
          nuovo_sito_annata = "sito 5 nel 2025")
est <- rbind(cbind(modello = "M0", unita = nomi[verifica$insieme], valuta(fit0, verifica)),
             cbind(modello = "M1", unita = nomi[verifica$insieme], valuta(fit1, verifica)))
set.seed(123)
cv <- NULL
for (gruppo in c("sito", "anno")) {
  pieghe <- kfold_split_grouped(K = 4, x = stima[[gruppo]])
  for (k in 1:4) for (cc in 0:1) {
    f <- adatta(stima[pieghe != k, ], stima[pieghe == k, ], cc)
    cv <- rbind(cv, cbind(modello = paste0("M", cc),
                          unita = ifelse(gruppo == "sito", "togli un sito (CV)",
                                         "togli un'annata (CV)"),
                          valuta(f, stima[pieghe == k, ])))
  }
}
tutto <- rbind(est, cv)
mae <- aggregate(err ~ modello + unita, tutto, mean)
mae$unita <- factor(mae$unita, levels = rev(c("togli un'annata (CV)", "togli un sito (CV)",
                                              "nuova annata 2025", "nuovo sito 5",
                                              "sito 5 nel 2025")))
larg <- reshape(mae, idvar = "unita", timevar = "modello", direction = "wide")
pa <- ggplot(mae, aes(err, unita)) +
  geom_segment(data = larg, aes(x = err.M0, xend = err.M1, y = unita, yend = unita),
               colour = "grey75", linewidth = 0.4) +
  geom_point(aes(colour = modello), size = 2) +
  geom_text(aes(label = modello, colour = modello), vjust = -0.9, size = 2.8, family = "serif") +
  scale_colour_manual(values = c(M0 = col_dati, M1 = col_accento)) +
  scale_x_continuous(labels = virgola, limits = c(0.3, 0.92)) +
  labs(x = "Errore assoluto medio (t/ha)", y = NULL,
       title = "Le covariate (M1) aiutano per le annate nuove, non per un sito fuori campo") +
  tema_manuale()
pb <- ggplot(cv, aes(pit)) +
  geom_histogram(breaks = seq(0, 1, 0.1), fill = "grey55", colour = "#fffff8") +
  geom_hline(yintercept = nrow(cv) / 2 / 10, colour = col_accento, linewidth = 0.3,
             linetype = 2) +
  facet_wrap(~ modello) +
  scale_x_continuous(labels = virgola, breaks = c(0, 0.5, 1)) +
  labs(x = "PIT (validazione incrociata per sito e per annata)", y = "Parcelle",
       title = "PIT: M0 irregolare (errori per sito e annata), M1 quasi uniforme con code scarse",
       subtitle = "tratteggio: altezza attesa con PIT uniforme") +
  tema_manuale()
p <- pa / pb + plot_layout(heights = c(1, 1))
salva_grafico(p, "grafici/cap16_validazione.png", width = 16, height = 14)
print(larg, digits = 3)
