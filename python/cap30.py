"""Capitolo 30 - Punteggi ordinali di resistenza (versione CmdStanPy).

Dati: agridat::lee.potatoblight, resistenza della patata alla peronospora in Nuova Zelanda,
punteggio 1-9 (9 = nessun danno); 1987, rilievo del 21 dicembre: 35 genotipi, 5 repliche.
Esportati da R (R/esporta_csv/cap30.R) in dati/python/cap30_potatoblight.csv, con gli indici
1..K di genotipo e replica come in R.
Modello: stan/30_ordinale.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap30.py
"""
import numpy as np
import pandas as pd

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap30_potatoblight.csv", dtype={"gen": str})
print("Frequenze dei punteggi:")
print(dat["y_i"].value_counts().sort_index().to_string())
genotipi = dat.drop_duplicates("gen_i").sort_values("gen_i")["gen"].to_list()

# --- Riferimento frequentista --------------------------------------------------------------------
# Il capitolo usa ordinal::clmm (logistica cumulativa con genotipo casuale, approssimazione di
# Laplace). In statsmodels c'è solo OrderedModel a effetti fissi, senza effetti casuali: con 35
# genotipi e molti punteggi tutti uguali a 9 la stima a effetti fissi diverge. Si riporta il
# risultato R.
print("Riferimento R (ordinal::clmm, dal capitolo): sd genotipi 4.161; soglie "
      "-5.99 -4.03 -2.74 -1.25 0.01 0.90 2.21 3.29; repliche 2-5 rispetto alla 1: "
      "-0.25 -0.96 -0.73 -1.50")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("30_ordinale")
fit = campiona(mod, {"N": len(dat), "K": 9, "G": len(genotipi), "R": int(dat["rep_i"].max()),
                     "y": dat["y_i"].to_numpy(), "gen": dat["gen_i"].to_numpy(),
                     "rep": dat["rep_i"].to_numpy()})
diagnostica(fit)
rh = fit.summary()["R_hat"].drop("lp__")
print(f"R-hat massimo: {rh.max():.4f} ({rh.idxmax()})")
print(riassunto(fit, ["cut", "s_g"]))
atteso = fit.stan_variable("punteggio_atteso")
ris = pd.DataFrame({"genotipo": genotipi, "punteggio_atteso": atteso.mean(axis=0)})
print("I dieci più resistenti:")
print(ris.sort_values("punteggio_atteso", ascending=False).head(10).round(4).to_string())
prob = fit.stan_variable("prob").mean(axis=0)       # G x K
migliore = int(np.argmax(atteso.mean(axis=0)))
print(f"Probabilità dei punteggi per {genotipi[migliore]}:", np.round(prob[migliore], 3))

# --- Grafico: punteggio atteso per genotipo con intervallo al 90% --------------------------------
ordine = np.argsort(atteso.mean(axis=0))
q = np.quantile(atteso[:, ordine], [0.05, 0.95], axis=0)
med = atteso[:, ordine].mean(axis=0)
x = np.arange(len(ordine))
fig, ax = nuova_figura()
ax.vlines(x, q[0], q[1], color="#999999", lw=1)
ax.plot(x, med, "o", color=COL_DATI, ms=3)
for k in (0, len(ordine) - 1):
    ax.plot(x[k], med[k], "o", color=COL_ACCENTO, ms=3.5)
    ax.annotate(genotipi[ordine[k]], (x[k], med[k]), xytext=(4, -12) if k == 0 else (0, 9),
                textcoords="offset points", ha="left" if k == 0 else "right", va="center",
                fontsize=8, color=COL_ACCENTO)
ax.text(x[1], 8.0, "media a posteriori e intervallo al 90%", fontsize=8, color="#888888")
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.set_xlabel("35 genotipi, dal più colpito al più resistente")
ax.set_ylabel("punteggio atteso (1 = distrutto, 9 = sano)")
ax.set_yticks(range(1, 10))
ax.spines["left"].set_bounds(1, 9)
ax.set_title("Peronospora 1987: i genotipi vanno da quasi distrutti a quasi sani",
             color=COL_DATI)
salva_figura(fig, "cap30")
