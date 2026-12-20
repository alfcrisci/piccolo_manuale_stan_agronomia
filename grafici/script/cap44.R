# Capitolo 44 - Grafico: DAG (a sinistra) e stime dell'effetto di VR nei due schemi (a destra).
# Eseguire dalla cartella del progetto.
library(cmdstanr); library(posterior); library(patchwork)
source("R/stile_grafici.R")

# --- DAG: nodi e frecce disegnati a mano ---
nodi <- data.frame(
  nome = c("Suolo", "Pendenza", "VR o FR", "NDVI", "Resa"),
  x = c(0, 0, 1, 2, 3), y = c(1.6, 0.4, 1, 1.6, 1),
  quando = c("pre", "pre", "trattamento", "post", "esito"))
frecce <- data.frame(
  da = c("Suolo", "Pendenza", "Suolo", "Suolo", "Pendenza", "VR o FR", "VR o FR", "NDVI"),
  a  = c("VR o FR", "VR o FR", "NDVI", "Resa", "Resa", "NDVI", "Resa", "Resa"),
  tipo = c("oss", "oss", rep("sempre", 6)))
frecce <- cbind(frecce,
  x = nodi$x[match(frecce$da, nodi$nome)], y = nodi$y[match(frecce$da, nodi$nome)],
  xend = nodi$x[match(frecce$a, nodi$nome)], yend = nodi$y[match(frecce$a, nodi$nome)])
accorcia <- function(f, rx = 0.5, ry = 0.14) {  # le frecce si fermano prima delle etichette (ellisse)
  dx <- f$xend - f$x; dy <- f$yend - f$y; l <- sqrt(dx^2 + dy^2); ux <- dx / l; uy <- dy / l
  r <- 1 / sqrt((ux / rx)^2 + (uy / ry)^2)
  transform(f, x = x + r * ux, y = y + r * uy, xend = xend - r * ux, yend = yend - r * uy)
}
frecce <- accorcia(frecce)
p_dag <- ggplot() +
  geom_segment(data = subset(frecce, tipo == "sempre"),
               aes(x = x, y = y, xend = xend, yend = yend), colour = col_dati, linewidth = 0.4,
               arrow = arrow(length = unit(5, "pt"), type = "closed")) +
  geom_segment(data = subset(frecce, tipo == "oss"),
               aes(x = x, y = y, xend = xend, yend = yend), colour = col_accento, linewidth = 0.4,
               linetype = "dashed", arrow = arrow(length = unit(5, "pt"), type = "closed")) +
  geom_text(data = nodi, aes(x = x, y = y, label = nome), family = "serif", size = 3.6) +
  geom_text(data = nodi, aes(x = x, y = y - 0.16, label = quando), family = "serif",
            size = 2.6, colour = "grey45") +
  annotate("text", x = 0.55, y = 0.05, label = "tratteggio: solo nei dati osservazionali",
           family = "serif", size = 2.6, colour = col_accento, hjust = 0) +
  coord_cartesian(xlim = c(-0.3, 3.3), ylim = c(0, 1.8)) +
  labs(title = "Chi causa chi") +
  tema_manuale() + theme(axis.text = element_blank(), axis.ticks = element_blank(),
                         axis.title = element_blank())

# --- Stime ---
dat <- read.csv("dati/44_causalita.csv")
mod <- cmdstan_model("stan/44_causalita.stan")
covariate <- list("nessun aggiustamento" = character(0),
                  "suolo + pendenza" = c("suolo_pre", "pendenza_pre"),
                  "suolo + pendenza + NDVI" = c("suolo_pre", "pendenza_pre", "ndvi_post"))
tab <- NULL
for (sc in c("randomizzato", "osservazionale")) for (an in names(covariate)) {
  d <- subset(dat, schema == sc)
  X <- scale(as.matrix(d[, covariate[[an]], drop = FALSE]), scale = FALSE)
  f <- mod$sample(data = list(N = nrow(d), B = 6, blocco = d$blocco,
                              vr = as.numeric(d$trattamento == "VR"),
                              P = ncol(X), X = X, resa = d$resa_t_ha),
                  chains = 4, parallel_chains = 4, seed = 123, refresh = 0, adapt_delta = 0.99,
                    iter_sampling = 2000)
  e <- as.numeric(f$draws("effetto_vr", format = "matrix"))
  tab <- rbind(tab, data.frame(schema = sc, analisi = an, med = median(e),
    q25 = quantile(e, 0.25), q75 = quantile(e, 0.75),
    q025 = quantile(e, 0.025), q975 = quantile(e, 0.975)))
}
print(tab, digits = 3)
tab$analisi <- factor(tab$analisi, levels = rev(names(covariate)))
tab$schema <- factor(tab$schema, levels = c("randomizzato", "osservazionale"))

p_stime <- ggplot(tab, aes(y = analisi)) +
  geom_vline(xintercept = 0.36, colour = col_accento, linewidth = 0.3, linetype = "dashed") +
  geom_vline(xintercept = 0.20, colour = "grey60", linewidth = 0.3, linetype = "dotted") +
  geom_segment(aes(x = q025, xend = q975, yend = analisi), colour = col_dati, linewidth = 0.3) +
  geom_segment(aes(x = q25, xend = q75, yend = analisi), colour = col_dati, linewidth = 1.2) +
  geom_point(aes(x = med), colour = col_dati, size = 1.8) +
  geom_text(data = data.frame(schema = factor("randomizzato", levels(tab$schema)),
                              x = c(0.37, 0.19), y = 3.45, lab = c("totale 0,36", "diretto 0,20"),
                              h = c(0, 1)),
            aes(x = x, y = y, label = lab, hjust = h), family = "serif", size = 2.6,
            colour = c(col_accento, "grey45")) +
  facet_wrap(~ schema, ncol = 1) +
  scale_x_continuous(labels = function(x) format(x, decimal.mark = ",")) +
  labs(title = "Aggiustare per suolo e pendenza; non per NDVI",
       x = "effetto di VR rispetto a FR (t/ha)", y = NULL) +
  tema_manuale()

salva_grafico(p_dag + p_stime + plot_layout(widths = c(1, 1.15)), "grafici/cap44.png",
              width = 18, height = 10)
