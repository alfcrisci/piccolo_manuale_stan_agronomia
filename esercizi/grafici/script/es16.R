# Esercizio 16: trend con errori AR(1) contro errori indipendenti, previsione un anno avanti
# (leave-future-out esatto: 10 rifit per modello) e, per confronto, PSIS-LOO.
# Kansas, agridat::nass.wheat dal 1970. Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
suppressPackageStartupMessages({library(cmdstanr); library(posterior); library(agridat)})
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)

data(nass.wheat); set.seed(123)
dat <- subset(nass.wheat, state == "Kansas" & year >= 1970)
dat$y <- dat$yield * 0.06725                          # t/ha
m_ar  <- cmdstan_model("esercizi/stan/es16_ar1.stan")
m_ind <- cmdstan_model("esercizi/stan/es16_indipendenti.stan")
campiona <- function(m, lista) m$sample(data = lista, chains = 4, parallel_chains = 4,
                                        seed = 123, refresh = 0, show_messages = FALSE)

# PSIS-LOO su tutta la serie (per confronto)
lista <- list(T = nrow(dat), anno = dat$year, y = dat$y, H = 1)
loo_ar <- campiona(m_ar, lista)$loo(); loo_ind <- campiona(m_ind, lista[1:3])$loo()
print(loo::loo_compare(list(AR1 = loo_ar, indipendenti = loo_ind)))

# Leave-future-out: stima fino all'anno t-1, previsione dell'anno t
lfo <- NULL; divergenze <- 0
for (t in which(dat$year >= 2002)) {
  st <- dat[1:(t - 1), ]
  l <- list(T = nrow(st), anno = st$year, y = st$y, H = 1)
  f_ar <- campiona(m_ar, l); f_ind <- campiona(m_ind, l[1:3])
  divergenze <- divergenze + sum(f_ar$diagnostic_summary(quiet = TRUE)$num_divergent) +
    sum(f_ind$diagnostic_summary(quiet = TRUE)$num_divergent)
  tc <- dat$year[t] - mean(st$year); tc_prec <- st$year[t - 1] - mean(st$year)
  a <- as_draws_df(f_ar$draws(c("a", "b", "phi", "sigma")))
  mu_ar <- a$a + a$b * tc + a$phi * (st$y[t - 1] - (a$a + a$b * tc_prec))
  b <- as_draws_df(f_ind$draws(c("a", "b", "sigma")))
  mu_ind <- b$a + b$b * tc
  for (k in 1:2) {
    mu <- if (k == 1) mu_ar else mu_ind; sg <- if (k == 1) a$sigma else b$sigma
    yrep <- rnorm(length(mu), mu, sg)
    lpd <- log(mean(dnorm(dat$y[t], mu, sg)))
    lfo <- rbind(lfo, data.frame(anno = dat$year[t], modello = c("AR(1)", "indipendenti")[k],
                                 y = dat$y[t], pred = mean(yrep),
                                 lo = quantile(yrep, 0.05), hi = quantile(yrep, 0.95), lpd = lpd))
  }
}
cat("divergenze nei 20 rifit:", divergenze, "\n")
print(aggregate(cbind(lpd, err = abs(pred - y)) ~ modello, lfo,
                function(x) c(somma = sum(x), media = mean(x))), digits = 3)
print(lfo, digits = 3)

tot <- aggregate(lpd ~ modello, lfo, sum)
lfo$pannello <- paste0(lfo$modello, ": elpd un anno avanti = ",
                       virgola(round(tot$lpd[match(lfo$modello, tot$modello)], 1)))
p <- ggplot(lfo, aes(anno)) +
  geom_segment(aes(xend = anno, y = lo, yend = hi), colour = col_dati, linewidth = 0.3) +
  geom_point(aes(y = pred), shape = 3, size = 1.6, colour = col_dati) +
  geom_point(aes(y = y), colour = col_accento, size = 1.6) +
  facet_wrap(~ pannello, ncol = 2) +
  scale_x_continuous(breaks = seq(2002, 2011, 3)) +
  scale_y_continuous(labels = virgola) +
  labs(x = "Anno previsto (stima sui soli anni precedenti)", y = "Resa del frumento (t/ha)",
       title = "Un anno avanti i due modelli prevedono quasi allo stesso modo",
       subtitle = "croce: previsione; segmento: intervallo al 90%; punto rosso: resa osservata") +
  tema_manuale()
salva_grafico(p, "esercizi/grafici/es16.png", width = 16, height = 9)
