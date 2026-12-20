# Esercizio 45: kernel esponenziale contro Matern 3/2 sulla validazione a blocchi (x > 350 m),
# piu' i due esercizi aggiuntivi (stabilita' pluriennale, suolo x clima). Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
suppressPackageStartupMessages({library(cmdstanr); library(posterior)})
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)
diag_fit <- function(f, vars) {
  s <- f$summary(vars); d <- f$diagnostic_summary(quiet = TRUE)
  cat("divergenze:", sum(d$num_divergent), " R-hat max:", round(max(s$rhat), 4),
      " ESS bulk min:", round(min(s$ess_bulk)), " ESS tail min:", round(min(s$ess_tail)), "\n")
}

campioni <- read.csv("dati/45_suolo_campioni.csv")
prova <- campioni$x_m > 350
stima <- campioni[!prova, ]; verifica <- campioni[prova, ]
dati_b <- list(N = nrow(stima), coord = as.matrix(stima[, c("x_m", "y_m")]), y = stima$soc_g_kg)

# kernel come funzioni della distanza
k_exp <- function(D, eta, rho) eta^2 * exp(-D / rho)
k_m32 <- function(D, eta, rho) eta^2 * (1 + sqrt(3) * D / rho) * exp(-sqrt(3) * D / rho)

predici_gp <- function(fit, oss, nuovi, kernel, n_draw = 1000, rumore = FALSE) {
  dr <- unclass(fit$draws(c("mu", "eta", "rho", "sigma"), format = "matrix"))
  dr <- dr[round(seq(1, nrow(dr), length.out = n_draw)), ]
  xo <- as.matrix(oss[, c("x_m", "y_m")]); xn <- as.matrix(nuovi[, c("x_m", "y_m")])
  D_oo <- as.matrix(dist(xo))
  D_no <- sqrt(outer(xn[, 1], xo[, 1], "-")^2 + outer(xn[, 2], xo[, 2], "-")^2)
  sim <- matrix(NA, n_draw, nrow(xn))
  for (s in 1:n_draw) {
    mu <- dr[s, "mu"]; eta <- dr[s, "eta"]; rho <- dr[s, "rho"]; sig <- dr[s, "sigma"]
    R <- chol(kernel(D_oo, eta, rho) + diag(sig^2, nrow(xo)))
    A <- backsolve(R, t(kernel(D_no, eta, rho)), transpose = TRUE)
    b <- backsolve(R, oss$soc_g_kg - mu, transpose = TRUE)
    media <- mu + drop(crossprod(A, b))
    varianza <- eta^2 - colSums(A^2) + if (rumore) sig^2 else 0
    sim[s, ] <- rnorm(nrow(xn), media, sqrt(pmax(varianza, 1e-10)))
  }
  sim
}
valuta <- function(sim, oss) {
  inf <- apply(sim, 2, quantile, 0.025); sup <- apply(sim, 2, quantile, 0.975)
  c(RMSE = sqrt(mean((apply(sim, 2, median) - oss)^2)),
    copertura95 = mean(oss >= inf & oss <= sup), ampiezza95 = mean(sup - inf))
}

fit_exp <- cmdstan_model("stan/45_kriging_suolo.stan")$sample(
  data = dati_b, chains = 4, parallel_chains = 4, seed = 123, refresh = 0)
fit_m32 <- cmdstan_model("esercizi/stan/es45_matern32.stan")$sample(
  data = dati_b, chains = 4, parallel_chains = 4, seed = 123, refresh = 0)
diag_fit(fit_exp, c("mu", "eta", "rho", "sigma")); diag_fit(fit_m32, c("mu", "eta", "rho", "sigma"))
print(fit_exp$summary(c("eta", "rho", "sigma"))); print(fit_m32$summary(c("eta", "rho", "sigma")))
set.seed(123); sim_exp <- predici_gp(fit_exp, stima, verifica, k_exp, rumore = TRUE)
set.seed(123); sim_m32 <- predici_gp(fit_m32, stima, verifica, k_m32, rumore = TRUE)
print(rbind(esponenziale = valuta(sim_exp, verifica$soc_g_kg),
            matern32 = valuta(sim_m32, verifica$soc_g_kg)))

riass <- function(sim, nome) data.frame(
  kernel = nome, osservato = verifica$soc_g_kg, mediana = apply(sim, 2, median),
  q025 = apply(sim, 2, quantile, 0.025), q975 = apply(sim, 2, quantile, 0.975),
  q25 = apply(sim, 2, quantile, 0.25), q75 = apply(sim, 2, quantile, 0.75))
dd <- rbind(riass(sim_exp, "Esponenziale (Matérn 1/2)"), riass(sim_m32, "Matérn 3/2"))
p <- ggplot(dd, aes(osservato, mediana)) +
  geom_abline(slope = 1, intercept = 0, colour = "grey70", linewidth = 0.3) +
  geom_linerange(aes(ymin = q025, ymax = q975), colour = "grey70", linewidth = 0.3) +
  geom_linerange(aes(ymin = q25, ymax = q75), colour = "grey35", linewidth = 0.8) +
  geom_point(size = 1.2, colour = col_dati) +
  facet_wrap(~ kernel) +
  scale_x_continuous(labels = virgola) + scale_y_continuous(labels = virgola) +
  labs(x = "SOC misurato nel blocco di verifica (g/kg)", y = "SOC previsto (g/kg)",
       title = "Nel blocco escluso i due kernel prevedono quasi allo stesso modo (RMSE 0,92 e 0,88 g/kg)") +
  tema_manuale()
salva_grafico(p, "esercizi/grafici/es45.png", width = 16, height = 9)

# --- aggiuntivo (a): stabilita' pluriennale ---
rese <- read.csv("dati/45_rese_pluriennali.csv")
fit_st <- cmdstan_model("esercizi/stan/es45_stabilita.stan")$sample(
  data = list(N = nrow(rese), C = 100, A = 6, cella = rese$cella, anno = rese$anno, y = rese$resa_t_ha),
  chains = 4, parallel_chains = 4, seed = 123, refresh = 0)
diag_fit(fit_st, c("mu", "tau_cella", "sigma", "u_cella", "u_anno"))
print(fit_st$summary(c("tau_cella", "sigma", "u_anno")))
u <- fit_st$draws("u_cella", format = "matrix")
p_sopra <- colMeans(u > 0)
print(table(cut(p_sopra, c(-0.01, 0.2, 0.8, 1), labels = c("stabilmente sotto", "incerta", "stabilmente sopra"))))

# --- aggiuntivo (b): suolo x clima ---
sc <- read.csv("dati/45_suolo_clima.csv")
print(table(anno = sc$anno, siccita = sc$indice_siccita))
fit_sc <- cmdstan_model("esercizi/stan/es45_suolo_clima.stan")$sample(
  data = list(N = nrow(sc), C = 100, A = 3, cella = sc$cella, anno = sc$anno, siccita = sc$indice_siccita,
              twi_c = sc$twi - mean(sc$twi), argilla_c = (sc$argilla_pct - mean(sc$argilla_pct)) / 5,
              y = sc$resa_t_ha),
  chains = 4, parallel_chains = 4, seed = 123, refresh = 0)
diag_fit(fit_sc, c("mu", "b_twi", "b_argilla", "b_sicc_twi", "b_sicc_argilla", "u_anno", "tau_cella", "sigma", "u_cella"))
print(fit_sc$summary(c("b_twi", "b_argilla", "b_sicc_twi", "b_sicc_argilla", "u_anno", "tau_cella", "sigma"),
                     mean, ~quantile(.x, c(0.05, 0.95)), prob_pos = ~mean(.x > 0)))
