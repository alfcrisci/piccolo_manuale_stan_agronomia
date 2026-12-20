# Esercizio 44 - Prove on-farm a strisce: randomizzate o confuse con la posizione.
# Eseguire dalla cartella del progetto.
library(cmdstanr); library(posterior)
source("R/stile_grafici.R")

str <- read.csv("dati/44_strisce.csv")
str$trattamento <- factor(str$trattamento, levels = c("FR", "VR", "ZR"))
mod_s <- cmdstan_model("esercizi/stan/es44_strisce.stan")
covariate <- list("nessun aggiustamento" = character(0), "suolo" = "suolo_pre",
                  "suolo + NDVI" = c("suolo_pre", "ndvi_post"))
tab <- NULL
for (sc in c("randomizzato", "confuso")) {
  d <- subset(str, schema == sc)
  print(coef(summary(lm(resa_t_ha ~ trattamento, data = d)))[2:3, 1:2])  # sbagliato: segmenti come repliche
  for (an in names(covariate)) {
    X <- scale(as.matrix(d[, covariate[[an]], drop = FALSE]), scale = FALSE)
    f <- mod_s$sample(data = list(N = nrow(d), S = 12, B = 4, striscia = d$striscia,
                                  blocco = d$blocco, tratt = as.integer(d$trattamento),
                                  P = ncol(X), X = X, resa = d$resa_t_ha),
                      chains = 4, parallel_chains = 4, seed = 123, refresh = 0, adapt_delta = 0.99)
    sm <- f$summary()
    cat(sc, an, "divergenze:", sum(f$diagnostic_summary()$num_divergent),
        "R-hat max:", round(max(sm$rhat, na.rm = TRUE), 4),
        "ESS min:", round(min(sm$ess_bulk, na.rm = TRUE)), "\n")
    for (v in c("VR_FR", "ZR_FR")) {
      e <- as.numeric(f$draws(v, format = "matrix"))
      tab <- rbind(tab, data.frame(schema = sc, analisi = an, contrasto = sub("_", " - ", v),
        med = median(e), q25 = quantile(e, 0.25), q75 = quantile(e, 0.75),
        q025 = quantile(e, 0.025), q975 = quantile(e, 0.975)))
    }
  }
}
print(tab, digits = 3)
tab$analisi <- factor(tab$analisi, levels = rev(names(covariate)))
tab$riquadro <- factor(paste(tab$schema, tab$contrasto, sep = ": "),
                       levels = c("randomizzato: VR - FR", "randomizzato: ZR - FR",
                                  "confuso: VR - FR", "confuso: ZR - FR"))
verita <- data.frame(riquadro = factor(levels(tab$riquadro), levels = levels(tab$riquadro)), v = c(0.341, -0.129, 0.341, -0.129))

p <- ggplot(tab, aes(y = analisi)) +
  geom_vline(xintercept = 0, colour = "grey80", linewidth = 0.3) +
  geom_vline(data = verita, aes(xintercept = v), colour = col_accento, linewidth = 0.3,
             linetype = "dashed") +
  geom_segment(aes(x = q025, xend = q975, yend = analisi), colour = col_dati, linewidth = 0.3) +
  geom_segment(aes(x = q25, xend = q75, yend = analisi), colour = col_dati, linewidth = 1.2) +
  geom_point(aes(x = med), colour = col_dati, size = 1.6) +
  facet_wrap(~ riquadro, ncol = 2) +
  scale_x_continuous(labels = function(x) format(x, decimal.mark = ",")) +
  labs(title = "Strisce confuse con la posizione: il confronto grezzo sbaglia, il suolo lo corregge",
       subtitle = "tratteggio: effetto totale di generazione (0,341 e -0,129 t/ha)",
       x = "effetto rispetto a FR (t/ha)", y = NULL) +
  tema_manuale()
salva_grafico(p, "esercizi/grafici/es44.png", width = 16, height = 11)
