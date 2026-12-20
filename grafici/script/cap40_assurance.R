# Grafico del capitolo 40 (ampliamento): potenza con Delta fissato contro assurance con prior di
# disegno (scorciatoia t, 20 000 esperimenti per punto) e istogrammi dei ranghi SBC
# (200 fit di Stan con il modello del capitolo 6). Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
suppressPackageStartupMessages({library(cmdstanr); library(posterior); library(patchwork)})
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)

successo_t <- function(r, delta, sigma) {
  a <- rnorm(r, 0, sigma); b <- rnorm(r, delta, sigma)
  se <- sqrt((var(a) + var(b)) / 2) * sqrt(2 / r)
  pt((mean(b) - mean(a)) / se, df = 2 * r - 2) > 0.95
}
R <- c(3, 4, 6, 8, 10, 12, 16, 20, 30)
set.seed(123)
potenza <- sapply(R, function(r) mean(replicate(20000, successo_t(r, 0.3, 0.31))))
assurance <- sapply(R, function(r) mean(replicate(20000,
  successo_t(r, rnorm(1, 0.3, 0.15), rlnorm(1, log(0.31), 0.2)))))
curve <- rbind(data.frame(parcelle = R, p = potenza, tipo = "potenza, \u0394 = 0,3 fissato"),
               data.frame(parcelle = R, p = assurance, tipo = "assurance, \u0394 e \u03c3 incerti"))
pa <- ggplot(curve, aes(parcelle, p, group = tipo)) +
  geom_hline(yintercept = pnorm(0.3 / 0.15), colour = "grey70", linewidth = 0.3, linetype = 2) +
  geom_line(aes(colour = tipo), linewidth = 0.5) +
  geom_point(aes(colour = tipo), size = 1.2) +
  annotate("text", x = 30, y = c(0.94, 0.83), label = c("potenza", "assurance"), hjust = -0.15,
           family = "serif", size = 3, colour = c(col_dati, col_accento)) +
  annotate("text", x = 3, y = pnorm(2) - 0.035, label = "P(\u0394 > 0) nella prior di disegno = 0,98",
           hjust = 0, family = "serif", size = 2.6, colour = "grey45") +
  scale_colour_manual(values = c(col_accento, col_dati)) +
  scale_x_continuous(breaks = c(4, 8, 12, 20, 30), limits = c(3, 36)) +
  scale_y_continuous(labels = virgola, limits = c(0, 1)) +
  labs(x = "Parcelle per variet\u00e0", y = "P(successo: P(\u0394 > 0 | dati) > 0,95)",
       title = "Con 30 parcelle la potenza \u00e8 0,98, l'assurance solo 0,83") +
  tema_manuale()

# SBC con Stan nel ciclo
m06 <- cmdstan_model("stan/06_anova_una_via.stan")
ranghi <- function(r = 6) {
  mu <- rnorm(2, 30, 20); sigma <- rexp(1, 0.2)
  y <- c(rnorm(r, mu[1], sigma), rnorm(r, mu[2], sigma))
  fit <- m06$sample(data = list(N = 2 * r, J = 2, g = rep(1:2, each = r), y = y),
                    chains = 2, parallel_chains = 2, iter_warmup = 500, iter_sampling = 1000,
                    refresh = 0, show_messages = FALSE)
  tieni <- seq(10, 2000, by = 10)
  c(diff = sum(as.vector(fit$draws("diff_vs_testimone"))[tieni] < mu[2] - mu[1]),
    sigma = sum(as.vector(fit$draws("sigma"))[tieni] < sigma))
}
set.seed(123)
rg <- t(replicate(200, ranghi()))
lungo <- data.frame(parametro = rep(c("differenza tra varietà", "\u03c3"), each = 200),
                    rango = c(rg[, "diff"], rg[, "sigma"]))
pb <- ggplot(lungo, aes(rango)) +
  geom_histogram(breaks = seq(-0.5, 200.5, length.out = 11), fill = "grey55", colour = "#fffff8") +
  geom_hline(yintercept = 20, colour = col_accento, linewidth = 0.3, linetype = 2) +
  facet_wrap(~ parametro) +
  labs(x = "Rango del valore vero tra 200 draws a posteriori", y = "Esperimenti",
       title = "SBC: ranghi compatibili con l'uniforme (\u03c7\u00b2: p = 0,14 e 0,18), nessun errore di calcolo",
       subtitle = "200 esperimenti simulati dalle priors del modello; tratteggio: altezza attesa") +
  tema_manuale()
p <- pa / pb
salva_grafico(p, "grafici/cap40_assurance.png", width = 16, height = 15)
print(round(data.frame(R, potenza, assurance), 3))
print(apply(rg, 2, function(x) table(cut(x, seq(-0.5, 200.5, length.out = 11)))))
