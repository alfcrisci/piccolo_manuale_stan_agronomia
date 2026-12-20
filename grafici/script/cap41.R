# Grafico del capitolo 41: correlazione grezza, correlazione residua e distribuzione congiunta
# dei contrasti VR - FR. Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)
suppressPackageStartupMessages({library(cmdstanr); library(posterior); library(patchwork)})

dat <- read.csv("dati/41_resa_proteina.csv")
dat$trattamento <- factor(dat$trattamento, levels = c("FR", "VR", "ZR"))
dati_stan <- list(N = nrow(dat), K = 3, B = 6,
  y = lapply(seq_len(nrow(dat)), \(i) c(dat$resa_t_ha[i], dat$proteina_pct[i])),
  tratt = as.integer(dat$trattamento), blocco = dat$blocco,
  soglia_resa = -0.20, soglia_proteina = 0)
fit <- cmdstan_model("stan/41_risposte_correlate.stan")$sample(
  data = dati_stan, chains = 4, parallel_chains = 4, seed = 123, refresh = 0, adapt_delta = 0.95)
s <- fit$summary()
cat("R-hat max:", max(s$rhat, na.rm = TRUE), " ESS bulk min:", min(s$ess_bulk, na.rm = TRUE),
    " ESS tail min:", min(s$ess_tail, na.rm = TRUE), "\n")

# (a) dati grezzi
r_grezza <- cor(dat$resa_t_ha, dat$proteina_pct)
pa <- ggplot(dat, aes(resa_t_ha, proteina_pct, colour = trattamento)) +
  geom_point(size = 1.8) +
  geom_text(data = aggregate(cbind(resa_t_ha, proteina_pct) ~ trattamento, dat, mean),
            aes(label = trattamento), size = 3.2, family = "serif", fontface = "bold",
            nudge_y = 0.45) +
  scale_colour_manual(values = col_tratt) +
  scale_x_continuous(labels = virgola) + scale_y_continuous(labels = virgola) +
  labs(title = paste0("a. Dati grezzi: r = +", virgola(round(r_grezza, 2))),
       x = "Resa (t/ha)", y = "Proteina (%)") + tema_manuale(9)

# (b) scarti dopo aver tolto trattamento e blocco
dat$sc_resa <- resid(lm(resa_t_ha ~ trattamento + factor(blocco), dat))
dat$sc_prot <- resid(lm(proteina_pct ~ trattamento + factor(blocco), dat))
rho <- as.numeric(fit$draws("rho_res", format = "matrix"))
pb <- ggplot(dat, aes(sc_resa, sc_prot)) +
  geom_hline(yintercept = 0, colour = "grey85", linewidth = 0.3) +
  geom_vline(xintercept = 0, colour = "grey85", linewidth = 0.3) +
  geom_point(size = 1.8, colour = col_dati) +
  scale_x_continuous(labels = virgola) + scale_y_continuous(labels = virgola) +
  labs(title = paste0("b. Scarti: r = ", virgola(round(cor(dat$sc_resa, dat$sc_prot), 2)),
                      ", \u03c1 stimato ", virgola(round(mean(rho), 2))),
       x = "Scarto di resa (t/ha)", y = "Scarto di proteina (punti %)") + tema_manuale(9)

# (c) distribuzione congiunta dei contrasti VR - FR
d <- fit$draws(c("delta", "successo"), format = "df")
dd <- data.frame(dresa = d$`delta[1]`, dprot = d$`delta[2]`)
pc <- ggplot(dd, aes(dresa, dprot)) +
  annotate("rect", xmin = -0.20, xmax = Inf, ymin = 0, ymax = Inf, fill = col_accento, alpha = 0.08) +
  geom_point(size = 0.25, alpha = 0.25, colour = col_dati) +
  geom_vline(xintercept = -0.20, colour = col_accento, linewidth = 0.3, linetype = 2) +
  geom_hline(yintercept = 0, colour = col_accento, linewidth = 0.3, linetype = 2) +
  scale_x_continuous(labels = virgola) + scale_y_continuous(labels = virgola) +
  labs(title = paste0("c. VR \u2212 FR: P(entrambi) = ", virgola(round(mean(d$successo), 2))),
       x = "\u0394 resa (t/ha)", y = "\u0394 proteina (punti %)") + tema_manuale(9)

p <- (pa | pb | pc) +
  plot_annotation(title = "La correlazione tra resa e proteina cambia segno quando si tolgono trattamenti e blocchi",
                  theme = tema_manuale())
salva_grafico(p, "grafici/cap41.png", width = 18, height = 7.5)
