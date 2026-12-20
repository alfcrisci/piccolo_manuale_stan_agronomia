"""Capitolo 33 - AMMI bayesiano (versione CmdStanPy).

Dati: agricolae::plrv, medie di 28 cloni di patata in 6 ambienti del Perù (come nei capitoli 21
e 26); esportate da R (R/esporta_csv/cap33.R) in dati/python/cap33_plrv_medie.csv con gli
indici 1..K dei fattori come in R.
Modello: stan/33_ammi.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap33.py
"""
import numpy as np
import pandas as pd

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
medie = leggi_csv("cap33_plrv_medie.csv", dtype={"Genotype": str})
cloni = medie.drop_duplicates("gen").sort_values("gen")["Genotype"].to_list()
ambienti = medie.drop_duplicates("amb").sort_values("amb")["Locality"].to_list()
Y = medie.pivot(index="gen", columns="amb", values="y").to_numpy()      # 28 x 6

# --- Riferimento classico (come agricolae::AMMI) -------------------------------------------------
# AMMI classico = decomposizione in valori singolari della matrice di interazione (medie
# doppiamente centrate). Le quote spiegate coincidono con la colonna "percent" di AMMI();
# i test F di AMMI() usano l'errore delle repliche e non sono ripetuti qui.
inter = Y - Y.mean(axis=1, keepdims=True) - Y.mean(axis=0, keepdims=True) + Y.mean()
U, d, Vt = np.linalg.svd(inter, full_matrices=False)
quota = 100 * d**2 / np.sum(d**2)
print("Quota d'interazione spiegata (%):",
      {f"PC{k + 1}": round(float(q), 1) for k, q in enumerate(quota[:5])})
segno = np.sign(Vt[0, 0])                  # stesso vincolo di Stan: primo ambiente positivo
print("PC1 ambienti, SVD sulle medie:", dict(zip(ambienti, np.round(segno * np.sqrt(d[0]) * Vt[0], 2).tolist())))

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("33_ammi")
fit = campiona(mod, {"N": len(medie), "G": 28, "E": 6, "gen": medie["gen"].to_numpy(),
                     "amb": medie["amb"].to_numpy(), "y": medie["y"].to_numpy()},
               adapt_delta=0.95)
diagnostica(fit)
rh = fit.summary()["R_hat"].drop("lp__")
print(f"R-hat massimo: {rh.max():.4f} ({rh.idxmax()})")
print(riassunto(fit, ["lambda", "sigma", "pc1_amb"]))
pg = fit.stan_variable("pc1_gen")
pa = fit.stan_variable("pc1_amb")
mu = fit.stan_variable("mu").mean()
x_g = mu + fit.stan_variable("a").mean(axis=0)
x_e = mu + fit.stan_variable("b").mean(axis=0)
q_g = np.quantile(pg, [0.05, 0.95], axis=0)
stabili = [c for c, lo, hi in zip(cloni, *q_g) if lo < 0 < hi]
print(f"Cloni con intervallo al 90% di PC1 che contiene lo zero (stabili): {len(stabili)}")
print(", ".join(stabili))

# --- Grafico: biplot AMMI1 con intervalli al 90% dei punteggi dei cloni --------------------------
fig, ax = nuova_figura()
ax.axhline(0, color="#bbbbbb", lw=0.6)
ax.vlines(x_g, q_g[0], q_g[1], color="#c8c8c8", lw=0.8)
ax.plot(x_g, pg.mean(axis=0), "o", color=COL_DATI, ms=3)
ax.plot(x_e, pa.mean(axis=0), "s", color=COL_ACCENTO, ms=5)
for nome, x, y in zip(ambienti, x_e, pa.mean(axis=0)):
    ax.annotate(nome, (x, y), xytext=(5, 3), textcoords="offset points", fontsize=8,
                color=COL_ACCENTO)
estremi = np.argsort(pg.mean(axis=0))[[0, 1, -1]]
for i in estremi:
    ax.annotate(cloni[i], (x_g[i], pg.mean(axis=0)[i]), xytext=(5, 0), textcoords="offset points",
                fontsize=7.5, color=COL_DATI, va="center")
ax.text(52, 2.8, "quadrati: ambienti\npunti: cloni (barre al 90%)", fontsize=8,
        color="#888888", ha="right", va="top")
ax.set_xlabel("resa media (t/ha)")
ax.set_ylabel("punteggio PC1 dell'interazione")
ax.set_title("I cloni più produttivi rendono di più nelle località LM-03 e Hyo-02",
             color=COL_DATI)
assi_range(ax, np.r_[x_g, x_e], np.r_[q_g.ravel(), pa.mean(axis=0)])
salva_figura(fig, "cap33")
