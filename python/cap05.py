"""Capitolo 5 - Regressione multipla in forma matriciale (versione CmdStanPy).

Dati: agridat::lasrosas.corn, 1999: resa (q/ha) in funzione di azoto, luminosità del suolo (bv) e
posizione topografica (E, HT, LO, W); la matrice X (azoto e bv standardizzati, topografia in tre
colonne 0/1, riferimento E) è costruita in R ed esportata in dati/python/cap05_lasrosas_X.csv
(R/esporta_csv/cap05.R).
Modello: stan/05_regressione_multipla.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap05.py
"""
import logging

import cmdstanpy
import numpy as np
import pandas as pd
import statsmodels.api as sm

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)
for _h in cmdstanpy.utils.get_logger().handlers:   # solo avvisi, niente messaggi INFO
    _h.setLevel(logging.WARNING)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap05_lasrosas_X.csv")
print(dat.groupby("topo")["yield"].mean().round(2))
colonne = ["azoto", "bv.1", "topoHT", "topoLO", "topoW"]
X = dat[colonne].to_numpy()
print(dat[colonne].head())

# --- Riferimento frequentista (lm(dat$yield ~ X) in R) -------------------------------------------
ols = sm.OLS(dat["yield"], sm.add_constant(dat[colonne])).fit()
print(ols.summary2().tables[1].iloc[:, :4])
print(f"R2 classico: {ols.rsquared:.3f}")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("05_regressione_multipla")
fit = campiona(mod, {"N": len(dat), "K": X.shape[1], "X": X, "y": dat["yield"].to_numpy()})
diagnostica(fit)
print(riassunto(fit, ["alpha", "beta", "sigma", "R2"]))
beta = fit.stan_variable("beta")
b_azoto = beta[:, 0] / dat["nitro"].std()
print("Effetto dell'azoto in q/ha per kg: mediana %.4f, IC 90%% [%.4f, %.4f]"
      % (np.median(b_azoto), *np.quantile(b_azoto, [0.05, 0.95])))

# --- Grafico: coefficienti con intervalli al 50% e al 90% ----------------------------------------
nomi = ["azoto (+1 sd)", "luminosità bv (+1 sd)", "colmo (HT)", "avvallamento (LO)",
        "pendio ovest (W)"]
ordine = np.argsort(np.median(beta, axis=0))
fig, ax = nuova_figura()
for riga, k in enumerate(ordine):
    q = np.quantile(beta[:, k], [0.05, 0.25, 0.5, 0.75, 0.95])
    col = COL_ACCENTO if q[0] > 0 or q[4] < 0 else COL_DATI
    ax.plot([q[0], q[4]], [riga, riga], color=col, lw=0.8)
    ax.plot([q[1], q[3]], [riga, riga], color=col, lw=2.4)
    ax.plot(q[2], riga, "o", color=col, ms=4)
    ax.text(q[4] + 0.3 if q[2] < 0 else q[0] - 0.3, riga,
            f"{q[2]:+.1f}".replace(".", ","), va="center", fontsize=8.5, color=col,
            ha="left" if q[2] < 0 else "right")
ax.axvline(0, color="#999999", lw=0.5)
ax.set_yticks(range(len(ordine)), [nomi[k] for k in ordine])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("effetto sulla resa (q/ha); topografia rispetto al pendio est;\ntratto spesso 50%, sottile 90%")
r2 = np.median(fit.stan_variable("R2"))
fig.suptitle(f"Lasrosas 1999: la topografia pesa più dell'azoto (R² = {r2:.2f})".replace(".", ","),
             x=0.01, ha="left", fontsize=10.5)
ax.spines["bottom"].set_position(("outward", 4))
salva_figura(fig, "cap05")
