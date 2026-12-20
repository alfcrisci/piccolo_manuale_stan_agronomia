# Grafico del capitolo 47: guadagno della dose variabile (draw per draw) e EVSI netto per cella.
# Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
suppressPackageStartupMessages({library(cmdstanr); library(posterior); library(patchwork)})
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)

# --- dose variabile ---
prove <- read.csv("dati/47_prove_dose.csv")
fit <- cmdstan_model("stan/47_dose_variabile.stan")$sample(
  data = list(N = nrow(prove), Z = 4, B = 4, zona = prove$zona, blocco = prove$blocco,
              n100 = prove$n_kg_ha / 100, y = prove$resa_t_ha),
  chains = 4, parallel_chains = 4, seed = 123, refresh = 0, adapt_delta = 0.99)
s <- fit$summary(setdiff(fit$metadata()$stan_variables, c("lp__", "log_lik")))
cat("R-hat max:", max(s$rhat, na.rm = TRUE), " ESS bulk min:", min(s$ess_bulk, na.rm = TRUE),
    " ESS tail min:", min(s$ess_tail, na.rm = TRUE), "\n")
P <- 260; CN <- 1.20; dosi <- seq(0, 200, by = 10)
a <- fit$draws("a", format = "matrix"); b <- fit$draws("b", format = "matrix")
g <- fit$draws("g", format = "matrix")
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
print(c(mean(guadagno), mean(guadagno > 0)))

# --- EVSI ---
campioni <- read.csv("dati/45_suolo_campioni.csv"); griglia <- read.csv("dati/45_griglia.csv")
fit_gp <- cmdstan_model("stan/45_kriging_suolo.stan")$sample(
  data = list(N = nrow(campioni), coord = as.matrix(campioni[, c("x_m", "y_m")]),
              y = campioni$soc_g_kg),
  chains = 4, parallel_chains = 4, seed = 123, refresh = 0)
th <- colMeans(fit_gp$draws(c("mu", "eta", "rho", "sigma"), format = "matrix"))
xo <- as.matrix(campioni[, c("x_m", "y_m")]); xg <- as.matrix(griglia[, c("x_m", "y_m")])
distanze <- function(A, B) sqrt(outer(A[, 1], B[, 1], "-")^2 + outer(A[, 2], B[, 2], "-")^2)
cov_exp <- function(D) th["eta"]^2 * exp(-D / th["rho"])
K_oo <- cov_exp(distanze(xo, xo)) + diag(th["sigma"]^2, nrow(xo))
K_go <- cov_exp(distanze(xg, xo))
m0 <- drop(th["mu"] + K_go %*% solve(K_oo, campioni$soc_g_kg - th["mu"]))
C0 <- cov_exp(distanze(xg, xg)) - K_go %*% solve(K_oo, t(K_go))
area <- 0.2; costo_corr <- 48; perdita <- 175; costo_campione <- 4.5
perdita_attesa <- function(m, s) sum(pmin(costo_corr * area, perdita * area * pnorm((15 - m) / s)))
base <- perdita_attesa(m0, sqrt(diag(C0)))
nodi <- qnorm((1:399 - 0.5) / 399)
evsi <- function(j) {
  v_y <- C0[j, j] + th["sigma"]^2
  s_dopo <- sqrt(pmax(diag(C0) - C0[, j]^2 / v_y, 1e-10))
  dopo <- sapply(m0[j] + sqrt(v_y) * nodi, function(y_new)
    perdita_attesa(m0 + C0[, j] / v_y * (y_new - m0[j]), s_dopo))
  base - mean(dopo)
}
candidate <- which(griglia$campionata == 0)
griglia$evsi_lordo <- NA
griglia$evsi_lordo[candidate] <- sapply(candidate, evsi)
griglia$evsi_netto <- griglia$evsi_lordo - costo_campione
print(summary(griglia$evsi_netto)); print(sum(griglia$evsi_netto > 0, na.rm = TRUE))

# --- grafico ---
p1 <- ggplot(data.frame(guadagno), aes(guadagno)) +
  geom_histogram(binwidth = 0.25, fill = "grey60", colour = "#fffff8", linewidth = 0.2) +
  geom_vline(xintercept = 0, colour = "grey30", linewidth = 0.3) +
  geom_vline(xintercept = 23, colour = col_accento, linewidth = 0.5) +
  annotate("text", x = 22.3, y = Inf, vjust = 1.5, hjust = 1, size = 2.8, family = "serif",
           colour = col_accento, label = "costo operativo in più\ndella VR: 23 €/ha") +
  annotate("text", x = 2.3, y = Inf, vjust = 1.5, hjust = 0, size = 2.8, family = "serif",
           colour = "grey30", label = sprintf("P(guadagno > 0) = %s", virgola(round(mean(guadagno > 0), 2)))) +
  scale_x_continuous(labels = virgola, breaks = c(0, 5, 10, 15, 20, 25)) +
  labs(subtitle = "Guadagno VR sulla migliore dose uniforme", x = "€/ha (prima dei costi operativi)",
       y = "draw") + tema_manuale(9)
cand <- griglia[candidate, ]
p2 <- ggplot(griglia, aes(x_m, y_m)) +
  geom_tile(data = cand, aes(fill = evsi_netto), width = 50, height = 40, colour = "#fffff8") +
  geom_point(data = campioni, size = 0.5, colour = "grey15") +
  geom_text(data = cand, aes(label = sub("-", "\u2212", virgola(round(evsi_netto, 1))),
                              colour = evsi_netto < -3), size = 1.9, family = "serif") +
  scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = "grey10")) +
  scale_fill_gradient(low = "grey40", high = "#f2efe6") +
  coord_equal(xlim = c(0, 500), ylim = c(0, 400), expand = FALSE) +
  labs(subtitle = "EVSI netto di un nuovo campione (€ per il campo)", x = "x (m)", y = "y (m)") +
  tema_manuale(9)
p <- p1 + p2 + plot_layout(widths = c(1, 1.15)) +
  plot_annotation(title = "La dose variabile non paga i suoi costi e un altro campione di suolo vale meno di quanto costa",
                  theme = tema_manuale())
salva_grafico(p, "grafici/cap47.png", width = 18, height = 8.5)
