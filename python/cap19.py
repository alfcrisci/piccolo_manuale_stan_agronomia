"""Capitolo 19 - Poisson misto: quadrato latino con conteggi (versione CmdStanPy).

Dati: agridat::cochran.wireworms, larve di elateridi in 25 parcelle a quadrato latino 5 x 5 dopo
5 fumiganti, esportati da R in dati/python/cap19_wireworms.csv (g: K = 1, M, N, O, P = 5).
Modello: stan/19_poisson_misto.stan, lo stesso del capitolo (righe, colonne e osservazione
casuali; adapt_delta = 0.99).
Uso, dalla cartella del progetto:  python python/cap19.py
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
LIVELLI = ["K", "M", "N", "O", "P"]

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap19_wireworms.csv")
print(dat.pivot(index="row", columns="col", values="worms"))
print(dat.groupby("trt")["worms"].mean())

# --- Riferimento frequentista --------------------------------------------------------------------
# glmer(worms ~ 0 + trt + (1|row) + (1|col) + (1|oss), poisson): statsmodels non ha un GLMM di
# Poisson con effetti incrociati per massima verosimiglianza. Come confronto parziale: glm di
# Poisson con righe e colonne fisse, e i valori di lme4 riportati nel capitolo.
glm = smf.glm("worms ~ 0 + C(trt) + C(row) + C(col)", data=dat,
              family=sm.families.Poisson()).fit()
print("glm Poisson (righe e colonne fisse), rapporti rispetto a K:",
      np.round(np.exp([glm.params[f"C(trt)[{t}]"] - glm.params["C(trt)[K]"]
                       for t in LIVELLI[1:]]), 2).tolist())
print(f"  dispersione di Pearson {glm.pearson_chi2 / glm.df_resid:.2f}")
print("Riferimento R (lme4::glmer, dal capitolo): fixef K 0.139, M 1.781, N 1.897, O 1.713, "
      "P 1.480; sd oss 0.087, col 0.00001 (fit singolare), row 0.284")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("19_poisson_misto")
fit = campiona(mod, {"N": len(dat), "J": 5, "R": 5, "C": 5, "g": dat["g"].to_numpy(),
                     "riga": dat["row"].to_numpy(), "colonna": dat["col"].to_numpy(),
                     "y": dat["worms"].to_numpy()}, adapt_delta=0.99)
diagnostica(fit)
print(riassunto(fit, ["lambda_tipico", "rapporto_vs_1", "sigma_r", "sigma_c", "sigma_e"]))

# --- Grafico: parcelle osservate e conteggio tipico con intervallo al 95% ------------------------
lam = fit.stan_variable("lambda_tipico")
fig, ax = nuova_figura()
for j, t in enumerate(LIVELLI):
    yy = dat.loc[dat["trt"] == t, "worms"].to_numpy()
    ax.plot(np.full(yy.size, j - 0.12), yy, "o", color=COL_DATI, alpha=0.6, ms=4, mew=0)
    q = np.quantile(lam[:, j], [0.025, 0.5, 0.975])
    ax.plot([j + 0.12] * 2, [q[0], q[2]], color=COL_ACCENTO, lw=2, solid_capstyle="butt")
    ax.plot(j + 0.12, q[1], "o", color=COL_ACCENTO, ms=5)
ax.text(0.25, lam[:, 0].mean() + 0.3, "conteggio tipico\n(mediana e 95%)", color=COL_ACCENTO,
        fontsize=8.5, va="bottom")
ax.text(1.8, 17, "parcelle", color=COL_DATI, fontsize=8.5, ha="right", va="center")
ax.set_xticks(range(5), LIVELLI)
ax.set_xlabel("fumigante")
ax.set_ylabel("larve per parcella")
ax.set_title("Wireworms: con K da 4 a 6 volte meno larve che con gli altri fumiganti")
ax.spines["left"].set_bounds(0, dat["worms"].max())
ax.spines["bottom"].set_bounds(0, 4)
salva_figura(fig, "cap19")
