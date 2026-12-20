# Grafico del capitolo 42: margine di una parcella nuova per FR, VR, ZR (small multiples),
# con margine atteso, CVaR al 10% e soglia di 1000 EUR/ha. Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
virgola <- function(x) format(x, decimal.mark = ",", big.mark = ".", trim = TRUE)
suppressPackageStartupMessages({library(cmdstanr); library(posterior)})

dat <- read.csv("dati/42_margine.csv")
eco <- read.csv("dati/42_parametri_economici.csv")
dat$trattamento <- factor(dat$trattamento, levels = eco$trattamento)
fit <- cmdstan_model("stan/42_decisione_economica.stan")$sample(
  data = list(N = nrow(dat), K = 3, B = 6, y = dat$resa_t_ha,
              tratt = as.integer(dat$trattamento), blocco = dat$blocco,
              prezzo = 260, sd_log_prezzo = 0.18, costo_N = 1.20,
              dose_N = eco$dose_N_kg_ha, costo_oper = eco$costo_oper_eur_ha,
              soglia_margine = 1000),
  chains = 4, parallel_chains = 4, seed = 123, refresh = 0)
s <- fit$summary()
cat("R-hat max:", max(s$rhat, na.rm = TRUE), " ESS bulk min:", min(s$ess_bulk, na.rm = TRUE), "\n")

M <- fit$draws("margine_nuovo", format = "matrix")
colnames(M) <- eco$trattamento
lungo <- data.frame(strategia = factor(rep(colnames(M), each = nrow(M)), levels = c("FR", "VR", "ZR")),
                    margine = as.vector(M))
cvar <- function(m, q = 0.10) mean(m[m <= quantile(m, q)])
sint <- data.frame(strategia = factor(colnames(M), levels = c("FR", "VR", "ZR")),
                   media = colMeans(M), cvar10 = apply(M, 2, cvar),
                   p1000 = colMeans(M < 1000))
sint$etichetta <- paste0("media ", virgola(round(sint$media)), " \u20ac/ha\n",
                         "P(M < 1000) = ", virgola(round(sint$p1000, 2)), "\n",
                         "CVaR 10% = ", virgola(round(sint$cvar10)), " \u20ac/ha")

p <- ggplot(lungo, aes(margine)) +
  geom_histogram(aes(fill = strategia), binwidth = 40, boundary = 1000, colour = NA, alpha = 0.85) +
  geom_vline(xintercept = 1000, colour = "grey55", linewidth = 0.3, linetype = 2) +
  geom_vline(data = sint, aes(xintercept = media), colour = col_dati, linewidth = 0.4) +
  geom_vline(data = sint, aes(xintercept = cvar10), colour = col_accento, linewidth = 0.4) +
  geom_text(data = sint, aes(x = 2150, y = Inf, label = etichetta), vjust = 1.2, hjust = 0,
            size = 2.6, family = "serif", colour = "grey25", lineheight = 0.95) +
  geom_text(data = sint, aes(x = 450, y = Inf, label = strategia, colour = strategia), vjust = 1.4,
            hjust = 0, size = 3.6, family = "serif", fontface = "bold") +
  scale_fill_manual(values = col_tratt) + scale_colour_manual(values = col_tratt) +
  scale_x_continuous(labels = virgola, breaks = seq(500, 2500, 500)) +
  coord_cartesian(xlim = c(450, 2800)) +
  facet_wrap(~ strategia, ncol = 1) +
  labs(x = "Margine parziale di una parcella nuova (\u20ac/ha)", y = NULL,
       title = "VR ha il margine atteso pi\u00f9 alto, ma le tre distribuzioni quasi si sovrappongono",
       subtitle = "linea nera: media; linea rossa: CVaR 10% (media del 10% peggiore); tratteggio: 1000 \u20ac/ha") +
  tema_manuale() +
  theme(strip.text = element_blank(), axis.text.y = element_blank(), axis.ticks.y = element_blank())
salva_grafico(p, "grafici/cap42.png", width = 16, height = 11)
