# Esporta in CSV (cartella dati/python/) i dati dei capitoli presi dai pacchetti R, per gli script
# Python in python/. Ogni capitolo ha il suo file R/esporta_csv/capNN.R con la stessa preparazione
# dei dati del capitolo. Uso, dalla cartella del progetto:  Rscript R/esporta_dati_python.R
dir.create("dati/python", showWarnings = FALSE, recursive = TRUE)
scrivi <- function(df, nome) {
  write.csv(df, file.path("dati/python", nome), row.names = FALSE)
  cat(sprintf("  %-40s %5d righe\n", nome, nrow(df)))
}
for (f in sort(list.files("R/esporta_csv", pattern = "^cap[0-9]+\\.R$", full.names = TRUE))) {
  cat(basename(f), "\n")
  local(source(f, local = TRUE))
}
