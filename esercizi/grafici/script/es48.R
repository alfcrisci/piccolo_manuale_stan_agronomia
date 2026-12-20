# Esercizio 48: mistura con peso 0,5 / 0,8 / 0,95 su 4, 12 e 20 blocchi dello scenario C
# prolungato (dati/48_conflitto_esteso.csv), confrontata con la prior debole.
# Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
suppressPackageStartupMessages({library(cmdstanr); library(posterior)})
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)

est <- read.csv("dati/48_conflitto_esteso.csv")
economia <- list(scala_sigma = 0.6, prezzo = 260, costo_diff = (35 - 12) - 1.20 * (180 - 125),
                 soglia = 0.2)
m48 <- cmdstan_model("stan/48_sensibilita_priori.stan")
stima <- function(d, peso, m1 = 0.30, s1 = 0.15)
  m48$sample(data = c(list(N = length(d), d = d, m1 = m1, s1 = s1, peso = peso, m2 = 0, s2 = 1),
                      economia),
             chains = 4, parallel_chains = 4, seed = 123, refresh = 0,
             adapt_delta = 0.95, show_messages = FALSE)
ris <- NULL
for (n in c(4, 12, 20)) {
  d <- est$differenza_t_ha[1:n]
  for (w in c(0.5, 0.8, 0.95, 0)) {                    # peso 0 = solo N(0; 1), la debole
    fit <- if (w == 0) stima(d, 1, m1 = 0, s1 = 1) else stima(d, w)
    dr <- as_draws_df(fit$draws(c("delta", "peso_post")))
    s <- fit$summary("delta")
    ris <- rbind(ris, data.frame(
      blocchi = n, media_oss = mean(d), prior = ifelse(w == 0, "debole", paste("peso", w)),
      mediana = median(dr$delta), P_VR = mean(dr$delta > 0), peso_post = mean(dr$peso_post),
      diverg = sum(fit$diagnostic_summary(quiet = TRUE)$num_divergent),
      rhat = s$rhat, ess = min(s$ess_bulk, s$ess_tail)))
  }
}
print(ris, digits = 3)

ris$prior <- factor(ris$prior, levels = c("peso 0.95", "peso 0.8", "peso 0.5", "debole"))
ult <- ris[ris$blocchi == 20, ]
p <- ggplot(ris, aes(blocchi, P_VR, group = prior)) +
  geom_line(aes(colour = prior == "debole"), linewidth = 0.5) +
  geom_point(aes(colour = prior == "debole"), size = 1.3) +
  geom_text(data = ult, aes(x = 20.6, label = sub("0.", "0,", prior, fixed = TRUE)), hjust = 0,
            size = 2.9, family = "serif", colour = "grey25") +
  scale_colour_manual(values = c(`FALSE` = col_dati, `TRUE` = col_accento)) +
  scale_x_continuous(breaks = c(4, 12, 20), limits = c(4, 24)) +
  scale_y_continuous(labels = virgola, limits = c(0, 1)) +
  labs(x = "Blocchi dello scenario C prolungato", y = "P(VR migliore)",
       title = "Con 20 blocchi la mistura resta sopra la debole: la media osservata risale verso zero",
       subtitle = "mistura w \u00b7 N(+0,30; 0,15) + (1 \u2212 w) \u00b7 N(0; 1); in rosso la prior debole N(0; 1)") +
  tema_manuale()
salva_grafico(p, "esercizi/grafici/es48.png", width = 16, height = 10)
