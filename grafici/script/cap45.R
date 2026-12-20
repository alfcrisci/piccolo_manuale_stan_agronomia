# Grafico del capitolo 45: mappa del SOC (mediana, ampiezza dell'intervallo al 95%, P(SOC < 15 g/kg)).
# Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
suppressPackageStartupMessages({library(cmdstanr); library(posterior); library(patchwork)})
campioni <- read.csv("dati/45_suolo_campioni.csv")
griglia  <- read.csv("dati/45_griglia.csv")
dati_stan <- list(N = nrow(campioni), coord = as.matrix(campioni[, c("x_m", "y_m")]),
                  y = campioni$soc_g_kg)
mod <- cmdstan_model("stan/45_kriging_suolo.stan")
fit <- mod$sample(data = dati_stan, chains = 4, parallel_chains = 4, seed = 123, refresh = 0)
s <- fit$summary()
cat("R-hat max:", max(s$rhat), " ESS bulk min:", min(s$ess_bulk), " ESS tail min:", min(s$ess_tail), "\n")
print(fit$summary(c("eta", "rho", "eta2_su_rho"), mean, sd, ~quantile(.x, c(0.05, 0.95))))

predici_gp <- function(fit, oss, nuovi, n_draw = 1000, rumore = FALSE) {
  dr <- unclass(fit$draws(c("mu", "eta", "rho", "sigma"), format = "matrix"))
  dr <- dr[round(seq(1, nrow(dr), length.out = n_draw)), ]
  xo <- as.matrix(oss[, c("x_m", "y_m")]); xn <- as.matrix(nuovi[, c("x_m", "y_m")])
  D_oo <- as.matrix(dist(xo))
  D_no <- sqrt(outer(xn[, 1], xo[, 1], "-")^2 + outer(xn[, 2], xo[, 2], "-")^2)
  sim <- matrix(NA, n_draw, nrow(xn))
  for (s in 1:n_draw) {
    mu <- dr[s, "mu"]; eta <- dr[s, "eta"]; rho <- dr[s, "rho"]; sig <- dr[s, "sigma"]
    R <- chol(eta^2 * exp(-D_oo / rho) + diag(sig^2, nrow(xo)))
    A <- backsolve(R, t(eta^2 * exp(-D_no / rho)), transpose = TRUE)
    b <- backsolve(R, oss$soc_g_kg - mu, transpose = TRUE)
    media  <- mu + drop(crossprod(A, b))
    varianza <- eta^2 - colSums(A^2) + if (rumore) sig^2 else 0
    sim[s, ] <- rnorm(nrow(xn), media, sqrt(pmax(varianza, 1e-10)))
  }
  sim
}
set.seed(123)
soc <- predici_gp(fit, campioni, griglia)
griglia$mediana  <- apply(soc, 2, median)
griglia$ampiezza <- apply(soc, 2, quantile, 0.975) - apply(soc, 2, quantile, 0.025)
griglia$p_sotto15 <- colMeans(soc < 15)
print(tapply(griglia$ampiezza, griglia$campionata, mean))
print(c(sum(griglia$p_sotto15 > 0.8), sum(griglia$p_sotto15 > 0.5)))
# controllo possibile solo con dati simulati: il SOC vero
print(table(vero_sotto15 = griglia$soc_vero_g_kg < 15, p_oltre_05 = griglia$p_sotto15 > 0.5))

virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)
mappa <- function(var, titolo, basso, alto, limiti = NULL) {
  ggplot(griglia, aes(x_m, y_m)) +
    geom_tile(aes(fill = .data[[var]]), width = 50, height = 40, colour = "#fffff8", linewidth = 0.3) +
    geom_point(data = campioni, size = 0.5, colour = "grey15") +
    geom_vline(xintercept = 350, colour = "grey30", linewidth = 0.3, linetype = 2) +
    scale_fill_gradient(low = basso, high = alto, limits = limiti, labels = virgola, n.breaks = 4) +
    coord_equal(expand = FALSE) +
    labs(subtitle = titolo, x = "x (m)", y = NULL, fill = NULL) +
    tema_manuale(9) +
    theme(legend.position = "bottom", legend.key.height = unit(5, "pt"),
          legend.key.width = unit(30, "pt"), legend.text = element_text(size = 6.5),
          axis.text = element_text(size = 7))
}
p <- mappa("mediana", "Mediana del SOC (g/kg)", "#f2efe6", "grey15") +
     labs(y = "y (m)") +
  mappa("ampiezza", "Ampiezza dell'intervallo al 95% (g/kg)", "#f2efe6", "grey15") +
  mappa("p_sotto15", "P(SOC < 15 g/kg)", "#f2efe6", col_accento, c(0, 1)) +
  plot_annotation(
    title = "Il SOC sotto 15 g/kg si concentra in alto a destra; dove non si è campionato l'intervallo è più del doppio",
    caption = "Punti: celle campionate. Linea tratteggiata: limite del blocco di validazione (x > 350 m).",
    theme = tema_manuale() + theme(plot.margin = margin(5, 14, 5, 5)))
salva_grafico(p, "grafici/cap45.png", width = 18, height = 8.5)
