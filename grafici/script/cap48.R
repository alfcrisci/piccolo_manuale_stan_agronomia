# Grafico del capitolo 48: (a) intervalli a posteriori di delta per 5 priors x 3 scenari
# (small multiples); (b) scenario C, P(VR migliore) al crescere dei blocchi (i 4 blocchi di C
# ripetuti), per prior debole, favorevole, mistura e mistura prudente.
# Eseguire dalla cartella del progetto (rifà i 35 fit, alcuni minuti).
source("R/stile_grafici.R")
suppressPackageStartupMessages({library(cmdstanr); library(posterior); library(patchwork)})
virgola <- function(x) format(x, decimal.mark = ",", trim = TRUE)

dat <- read.csv("dati/48_differenze_appaiate.csv")
priori <- data.frame(
  prior = c("debole", "conservativa", "favorevole", "sfavorevole", "mistura"),
  m1 = c(0, 0, 0.30, -0.20, 0.30), s1 = c(1, 0.20, 0.15, 0.15, 0.15),
  peso = c(1, 1, 1, 1, 0.8), m2 = 0, s2 = 1)
economia <- list(scala_sigma = 0.6, prezzo = 260, costo_diff = (35 - 12) - 1.20 * (180 - 125),
                 soglia = 0.2)
m48 <- cmdstan_model("stan/48_sensibilita_priori.stan")
stima <- function(d, pr)
  m48$sample(data = c(list(N = length(d), d = d), economia,
                      as.list(pr[c("m1", "s1", "peso", "m2", "s2")])),
             chains = 4, parallel_chains = 4, seed = 123, refresh = 0,
             adapt_delta = 0.95, show_messages = FALSE)

# (a) intervalli per scenario e prior
int <- NULL
for (sc in c("A", "B", "C")) for (i in 1:5) {
  dl <- as.vector(stima(dat$differenza_t_ha[dat$scenario == sc], priori[i, ])$draws("delta"))
  q <- quantile(dl, c(0.025, 0.25, 0.5, 0.75, 0.975))
  int <- rbind(int, data.frame(scenario = sc, prior = priori$prior[i], q2.5 = q[1], q25 = q[2],
                               q50 = q[3], q75 = q[4], q97.5 = q[5], pvr = mean(dl > 0)))
}
int$prior <- factor(int$prior, levels = rev(priori$prior))
medie <- aggregate(differenza_t_ha ~ scenario, dat, mean)
etich <- c(A = "A: 4 blocchi, \u0394 vero +0,30", B = "B: 20 blocchi, \u0394 vero +0,30",
           C = "C: 4 blocchi, \u0394 vero \u22120,20")
int$pannello <- etich[int$scenario]; medie$pannello <- etich[medie$scenario]
pa <- ggplot(int, aes(y = prior)) +
  geom_vline(xintercept = 0, colour = "grey75", linewidth = 0.3) +
  geom_vline(data = medie, aes(xintercept = differenza_t_ha), colour = "grey55",
             linewidth = 0.3, linetype = 2) +
  geom_segment(aes(x = q2.5, xend = q97.5, yend = prior), colour = col_dati, linewidth = 0.3) +
  geom_segment(aes(x = q25, xend = q75, yend = prior),
               colour = ifelse(int$prior == "mistura", col_accento, col_dati), linewidth = 1.3) +
  geom_point(aes(x = q50), size = 1.3, colour = "white") +
  geom_text(aes(x = 0.95, label = virgola(round(pvr, 2))), size = 2.6, family = "serif",
            colour = "grey30", hjust = 1) +
  facet_wrap(~ pannello, ncol = 3) +
  scale_x_continuous(labels = virgola, breaks = c(-0.5, 0, 0.5)) +
  coord_cartesian(xlim = c(-0.8, 0.95)) +
  labs(x = "\u0394 = VR \u2212 FR (t/ha); a destra P(VR migliore)", y = NULL,
       title = "Con 4 blocchi la conclusione dipende dalla prior; con 20 blocchi quasi no",
       subtitle = "segmento spesso: 50%; sottile: 95%; tratteggio: media osservata") +
  tema_manuale()

# (b) scenario C: piu' blocchi con la stessa media e dispersione
dC <- dat$differenza_t_ha[dat$scenario == "C"]
prova <- rbind(priori[c(1, 3, 5), ],
               data.frame(prior = "mistura prudente", m1 = 0.30, s1 = 0.15, peso = 0.5,
                          m2 = 0, s2 = 0.5))
bl <- NULL
for (k in c(1, 2, 3, 5, 10)) for (i in 1:4) {
  dl <- as.vector(stima(rep(dC, k), prova[i, ])$draws("delta"))
  bl <- rbind(bl, data.frame(blocchi = 4 * k, prior = prova$prior[i], pvr = mean(dl > 0)))
}
ult <- bl[bl$blocchi == 4, ]
pb <- ggplot(bl, aes(blocchi, pvr, group = prior)) +
  geom_line(aes(colour = prior == "mistura"), linewidth = 0.5) +
  geom_point(aes(colour = prior == "mistura"), size = 1.2) +
  geom_text(data = ult, aes(x = 3.4, label = prior), hjust = 1, size = 2.8, family = "serif",
            colour = "grey25") +
  scale_colour_manual(values = c(`FALSE` = col_dati, `TRUE` = col_accento)) +
  scale_x_continuous(breaks = c(4, 8, 12, 20, 40), limits = c(-6, 41)) +
  scale_y_continuous(labels = virgola, breaks = c(0, 0.25, 0.5, 0.75, 1)) +
  labs(x = "Blocchi (i 4 blocchi di C ripetuti)", y = "P(VR migliore)",
       title = "Scenario C: la mistura 0,8/0,2 lascia la prior favorevole solo verso 20 blocchi") +
  tema_manuale()

p <- pa / pb + plot_layout(heights = c(1.1, 1))
salva_grafico(p, "grafici/cap48.png", width = 17, height = 15)
print(int, digits = 2); print(bl, digits = 2)
