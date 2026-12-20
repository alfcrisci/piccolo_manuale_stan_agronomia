# Esercizio 40: differenza di 0,5 t/ha, potenza (Delta fissato) e assurance (prior di disegno
# Delta ~ N(0,5; 0,15), sigma lognormale intorno a 0,31). Scorciatoia t, 20 000 esperimenti per punto.
# Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)
successo_t <- function(r, delta, sigma) {
  a <- rnorm(r, 0, sigma); b <- rnorm(r, delta, sigma)
  se <- sqrt((var(a) + var(b)) / 2) * sqrt(2 / r)
  pt((mean(b) - mean(a)) / se, df = 2 * r - 2) > 0.95
}
potenza_t <- function(r, delta, sigma, nsim = 20000)
  mean(replicate(nsim, successo_t(r, delta, sigma)))
R <- c(3, 4, 6, 8, 12, 20)
set.seed(123)
pot <- sapply(R, potenza_t, delta = 0.5, sigma = 0.31)
ass <- sapply(R, function(r) mean(replicate(20000,
  successo_t(r, rnorm(1, 0.5, 0.15), rlnorm(1, log(0.31), 0.2)))))
print(round(data.frame(R, pot, ass), 3))
d <- rbind(data.frame(r = R, p = pot, tipo = "potenza"), data.frame(r = R, p = ass, tipo = "assurance"))
p <- ggplot(d, aes(r, p, group = tipo)) +
  geom_hline(yintercept = 0.8, colour = "grey70", linewidth = 0.3, linetype = 2) +
  geom_line(aes(colour = tipo), linewidth = 0.5) + geom_point(aes(colour = tipo), size = 1.3) +
  annotate("text", x = 20.5, y = c(pot[6], ass[6]), label = c("potenza", "assurance"), hjust = 0,
           family = "serif", size = 3, colour = c(col_dati, col_accento)) +
  scale_colour_manual(values = c(assurance = col_accento, potenza = col_dati)) +
  scale_x_continuous(breaks = R, limits = c(3, 24)) +
  scale_y_continuous(labels = virgola, limits = c(0.4, 1)) +
  labs(x = "Parcelle per variet\u00e0", y = "P(successo)",
       title = "Per 0,5 t/ha bastano 6 parcelle con la potenza, ne servono 8 con l'assurance",
       subtitle = "successo: P(\u0394 > 0 | dati) > 0,95; tratteggio: 0,8") +
  tema_manuale()
salva_grafico(p, "esercizi/grafici/es40.png")
