# Stile dei grafici del manuale, ispirato a E. R. Tufte (Beautiful Evidence, 2006).
# Principi: massimo rapporto dati/inchiostro, niente decorazioni inutili, etichette dirette
# al posto delle legende, small multiples per i confronti, assi che mostrano l'intervallo dei dati.
# Uso: source("R/stile_grafici.R") all'inizio di uno script che produce un grafico del manuale.

suppressPackageStartupMessages(library(ggplot2))

# Colori: un grigio scuro per i dati, un solo colore d'accento per ciò che conta,
# una palette per i trattamenti leggibile anche dai daltonici (Okabe-Ito).
col_dati    <- "grey25"
col_accento <- "#B2182B"
col_tratt   <- c(FR = "#0072B2", VR = "#D55E00", ZR = "#009E73")

tema_manuale <- function(base_size = 11) {
  theme_minimal(base_size = base_size, base_family = "serif") +
    theme(
      panel.grid       = element_blank(),
      axis.line        = element_blank(),
      axis.ticks       = element_line(colour = "grey40", linewidth = 0.3),
      axis.ticks.length = unit(3, "pt"),
      axis.text        = element_text(colour = "grey30"),
      axis.title       = element_text(colour = "grey30", size = rel(0.9)),
      plot.title       = element_text(face = "plain", size = rel(1.05), hjust = 0),
      plot.title.position = "plot",
      plot.subtitle    = element_text(colour = "grey35", size = rel(0.9)),
      plot.caption     = element_text(colour = "grey45", size = rel(0.75), hjust = 0),
      strip.text       = element_text(hjust = 0, colour = "grey20"),
      legend.position  = "none",          # preferire etichette dirette
      plot.background  = element_rect(fill = "#fffff8", colour = NA),
      panel.background = element_rect(fill = "#fffff8", colour = NA)
    )
}

# Assi "range frame" alla Tufte: le linee degli assi coprono solo l'intervallo dei dati.
assi_range <- function(x, y) {
  list(
    annotate("segment", x = min(x), xend = max(x), y = -Inf, yend = -Inf,
             colour = "grey40", linewidth = 0.3),
    annotate("segment", x = -Inf, xend = -Inf, y = min(y), yend = max(y),
             colour = "grey40", linewidth = 0.3)
  )
}

# Salvataggio uniforme: 16 x 10 cm, 300 dpi, sfondo carta.
salva_grafico <- function(p, file, width = 16, height = 10) {
  ggsave(file, p, width = width, height = height, units = "cm", dpi = 300, bg = "#fffff8")
}
