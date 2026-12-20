# Piccolo manuale di Stan per la ricerca agronomica

Alfonso Crisci — Istituto per la BioEconomia (IBE), Consiglio Nazionale delle Ricerche (CNR)
Marco Napoli — DAGRI, Università degli Studi di Firenze

**Leggi il manuale:** <https://alfcrisci.github.io/piccolo_manuale_stan_agronomia/>

**Scarica il PDF:** <https://alfcrisci.github.io/piccolo_manuale_stan_agronomia/piccolo_manuale_stan_agronomia.pdf>

Libro Quarto con 48 capitoli. I capitoli 1–40 usano dati reali di pacchetti R; i capitoli 41–48
(parte *Dalla stima alla decisione*) usano dati simulati a partire da dati di campo, in `dati/`.
Ogni capitolo ha un file `.qmd` (testo e codice R) e un modello in `stan/`.
Lo stile (impaginazione e grafici) si ispira a E. R. Tufte, *Beautiful Evidence*: vedi `stile.scss`
e `R/stile_grafici.R`; gli script che producono i grafici dei nuovi capitoli sono in `grafici/script/`.
La cartella `esercizi/` contiene gli esercizi svolti (`es01.qmd` … `es48.qmd`) e, in
`esercizi/stan/`, i modelli modificati usati nelle soluzioni.

1. Installa R, RStudio, Quarto e i pacchetti elencati in `index.qmd`.
2. Apri questa cartella in RStudio e premi *Render Book* (oppure `quarto render`).

La prima compilazione richiede tempo: ogni modello Stan viene compilato in C++ e alcuni
capitoli (per esempio il 40, con circa mille stime) girano a lungo; poi i risultati restano in
cache. Serve una versione di R in cui sia installato `cmdstanr` (con CmdStan); se in RStudio o nel
PATH c'è un'altra versione, indicala a Quarto con la variabile d'ambiente `QUARTO_R`.
Il PDF si ottiene con `quarto render --to pdf` (serve una distribuzione LaTeX, per esempio
MiKTeX o TinyTeX).
I capitoli 7 e 8 scaricano i dati con `statforbiology::getAgroData()`.

## Versione Python

La cartella `python/` contiene la versione CmdStanPy dei 48 capitoli: `capNN.py` usa lo stesso
modello `stan/`, gli stessi dati (esportati da R in `dati/python/` con `R/esporta_dati_python.R`) e
lo stesso seme, ed è stato eseguito per verifica (output in `python/_verifica/`, grafici in
`python/grafici/`). Si lancia dalla cartella del progetto:

```
pip install "cmdstanpy==1.3.2" pandas numpy scipy statsmodels arviz matplotlib
python -m cmdstanpy.install_cmdstan --version 2.36.0
python python/cap01.py
```

L'appendice *Da R a Python* del libro spiega le corrispondenze tra i due linguaggi e come usare la
GPU su JupyterHub.

## Licenza

Testo, figure e codice sono distribuiti con licenza Creative Commons Attribuzione 4.0 Internazionale
(CC BY 4.0): vedi `LICENSE.md` e <https://creativecommons.org/licenses/by/4.0/deed.it>.
