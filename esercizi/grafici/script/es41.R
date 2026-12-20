# Grafici dell'esercizio 41: (1) bivariato contro due univariati; (2) VR - FR in 30 ambienti.
# Eseguire dalla cartella del progetto.
source("R/stile_grafici.R")
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)
suppressPackageStartupMessages({library(cmdstanr); library(posterior)})

# ---- 1. Modello bivariato del capitolo e due modelli univariati ----
dat <- read.csv("dati/41_resa_proteina.csv")
dat$trattamento <- factor(dat$trattamento, levels = c("FR", "VR", "ZR"))
dati_stan <- list(N = nrow(dat), K = 3, B = 6,
  y = lapply(seq_len(nrow(dat)), \(i) c(dat$resa_t_ha[i], dat$proteina_pct[i])),
  tratt = as.integer(dat$trattamento), blocco = dat$blocco,
  soglia_resa = -0.20, soglia_proteina = 0)
fit <- cmdstan_model("stan/41_risposte_correlate.stan")$sample(
  data = dati_stan, chains = 4, parallel_chains = 4, seed = 123, refresh = 0, adapt_delta = 0.95)
d <- fit$draws(c("delta", "successo"), format = "df")

m_uni <- cmdstan_model("esercizi/stan/es41_univariato.stan")
stima_uni <- function(y, centro, scala)
  m_uni$sample(data = list(N = nrow(dat), K = 3, B = 6, y = y, tratt = as.integer(dat$trattamento),
                           blocco = dat$blocco, centro = centro, scala = scala),
               chains = 4, parallel_chains = 4, seed = 123, refresh = 0, adapt_delta = 0.95)
f_resa <- stima_uni(dat$resa_t_ha, 6, 1.5)
f_prot <- stima_uni(dat$proteina_pct, 13, 3)
for (f in list(f_resa, f_prot)) {
  s <- f$summary()
  cat("divergenze:", sum(f$diagnostic_summary()$num_divergent),
      " R-hat max:", max(s$rhat), " ESS min:", min(s$ess_bulk, s$ess_tail), "\n")
}
dr_u <- as.numeric(f_resa$draws("delta", format = "matrix"))
dp_u <- as.numeric(f_prot$draws("delta", format = "matrix"))
confronto <- data.frame(
  modello = c("bivariato", "due univariati"),
  dresa = c(mean(d$`delta[1]`), mean(dr_u)), sd_dresa = c(sd(d$`delta[1]`), sd(dr_u)),
  dprot = c(mean(d$`delta[2]`), mean(dp_u)), sd_dprot = c(sd(d$`delta[2]`), sd(dp_u)),
  p_resa = c(mean(d$`delta[1]` > -0.2), mean(dr_u > -0.2)),
  p_prot = c(mean(d$`delta[2]` > 0), mean(dp_u > 0)),
  congiunta = c(mean(d$successo), mean(dr_u > -0.2 & dp_u > 0)),
  cor_contrasti = c(cor(d$`delta[1]`, d$`delta[2]`), cor(dr_u, dp_u)))
print(confronto, digits = 3)

punti <- rbind(
  data.frame(pannello = "Modello bivariato", dresa = d$`delta[1]`, dprot = d$`delta[2]`),
  data.frame(pannello = "Due modelli univariati", dresa = dr_u, dprot = dp_u))
punti$pannello <- factor(punti$pannello, levels = c("Modello bivariato", "Due modelli univariati"))
etich <- data.frame(pannello = factor(levels(punti$pannello), levels = levels(punti$pannello)),
  testo = paste0("correlazione ", virgola(round(confronto$cor_contrasti, 2)),
                 "\nP(entrambi) = ", virgola(round(confronto$congiunta, 2))))
p1 <- ggplot(punti, aes(dresa, dprot)) +
  annotate("rect", xmin = -0.20, xmax = Inf, ymin = 0, ymax = Inf, fill = col_accento, alpha = 0.08) +
  geom_point(size = 0.25, alpha = 0.25, colour = col_dati) +
  geom_vline(xintercept = -0.20, colour = col_accento, linewidth = 0.3, linetype = 2) +
  geom_hline(yintercept = 0, colour = col_accento, linewidth = 0.3, linetype = 2) +
  geom_text(data = etich, aes(x = -1.05, y = -1.25, label = testo), hjust = 0, vjust = 0,
            size = 2.7, family = "serif", colour = "grey25") +
  facet_wrap(~ pannello) +
  scale_x_continuous(labels = virgola) + scale_y_continuous(labels = virgola) +
  coord_cartesian(xlim = c(-1.05, 1.05), ylim = c(-1.25, 1.6)) +
  labs(x = "\u0394 resa VR \u2212 FR (t/ha)", y = "\u0394 proteina VR \u2212 FR (punti %)",
       title = "Stesse marginali, ma i due univariati perdono il legame tra i contrasti") +
  tema_manuale()
salva_grafico(p1, "esercizi/grafici/es41.png", width = 16, height = 8.5)

# ---- 2. Esercizio aggiuntivo: prova multi-ambiente ----
ma <- read.csv("dati/41_multi_ambiente.csv")
ma$trattamento <- factor(ma$trattamento, levels = c("FR", "VR", "ZR"))
pareggio <- (1.20 * (125 - 180) + (35 - 12)) / 260      # Δresa che pareggia i costi: -0,165 t/ha
f_ma <- cmdstan_model("esercizi/stan/es41_multi_ambiente.stan")$sample(
  data = list(N = nrow(ma), K = 3, E = 30, B = 4, tratt = as.integer(ma$trattamento),
              amb = ma$ambiente, blocco = ma$blocco, y = ma$resa_t_ha, delta_pareggio = pareggio),
  chains = 4, parallel_chains = 4, seed = 123, refresh = 0, adapt_delta = 0.95)
s <- f_ma$summary()
cat("multi-ambiente  divergenze:", sum(f_ma$diagnostic_summary()$num_divergent),
    " R-hat max:", max(s$rhat, na.rm = TRUE), " ESS min:", min(s$ess_bulk, s$ess_tail, na.rm = TRUE), "\n")
print(f_ma$summary(c("mu", "s_a", "s_b", "s_ta", "sigma", "delta_medio", "delta_nuovo", "vr_conviene_nuovo")))
cat("pareggio:", pareggio, "\n")
da <- f_ma$draws("delta_amb", format = "matrix")
dn <- as.numeric(f_ma$draws("delta_nuovo", format = "matrix"))
dm <- as.numeric(f_ma$draws("delta_medio", format = "matrix"))
cat("P(medio > 0):", mean(dm > 0), " P(nuovo > 0):", mean(dn > 0),
    " P(nuovo > pareggio):", mean(dn > pareggio), "\n")
print(quantile(dn, c(0.025, 0.5, 0.975)))
cat("ambienti con media VR - FR > 0:", sum(colMeans(da) > 0), " con P(> pareggio) > 0,9:",
    sum(colMeans(da > pareggio) > 0.9), " con P(> 0) > 0,9:", sum(colMeans(da > 0) > 0.9), "\n")
print(range(colMeans(da)))

amb <- data.frame(ambiente = 1:30, media = colMeans(da),
                  q025 = apply(da, 2, quantile, 0.025), q975 = apply(da, 2, quantile, 0.975),
                  q25 = apply(da, 2, quantile, 0.25), q75 = apply(da, 2, quantile, 0.75),
                  tipo = "ambiente della prova")
nuovo <- data.frame(ambiente = 0, media = mean(dn), q025 = quantile(dn, 0.025), q975 = quantile(dn, 0.975),
                    q25 = quantile(dn, 0.25), q75 = quantile(dn, 0.75), tipo = "ambiente nuovo")
amb <- amb[order(amb$media), ]
tab <- rbind(amb, nuovo)
tab$pos <- seq_len(nrow(tab))
p2 <- ggplot(tab, aes(x = pos)) +
  geom_hline(yintercept = 0, colour = "grey80", linewidth = 0.3) +
  geom_hline(yintercept = pareggio, colour = col_accento, linewidth = 0.3, linetype = 2) +
  geom_linerange(aes(ymin = q025, ymax = q975, colour = tipo), linewidth = 0.3) +
  geom_linerange(aes(ymin = q25, ymax = q75, colour = tipo), linewidth = 1) +
  geom_point(aes(y = media, colour = tipo), size = 1.3) +
  annotate("text", x = 31, y = max(tab$q975) + 0.04, label = "ambiente\nnuovo", size = 2.6,
           family = "serif", colour = col_accento, lineheight = 0.9) +
  annotate("text", x = 30, y = pareggio - 0.05, hjust = 1, size = 2.6, family = "serif",
           colour = col_accento, label = "sotto questa linea VR non ripaga i suoi costi") +
  scale_colour_manual(values = c("ambiente della prova" = col_dati, "ambiente nuovo" = col_accento)) +
  scale_y_continuous(labels = virgola) +
  scale_x_continuous(breaks = NULL) +
  labs(x = "30 ambienti (5 siti \u00d7 6 anni), ordinati per vantaggio stimato", y = "Resa VR \u2212 FR (t/ha)",
       title = paste0("VR rende di pi\u00f9 quasi ovunque; in un ambiente nuovo ripaga i costi con probabilit\u00e0 ",
                      virgola(round(mean(dn > pareggio), 2)))) +
  tema_manuale()
salva_grafico(p2, "esercizi/grafici/es41b.png", width = 16, height = 9)
