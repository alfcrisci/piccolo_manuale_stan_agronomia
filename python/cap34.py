"""Capitolo 34 - Regressione congiunta con una covariata climatica (versione CmdStanPy).

Dati: agridat::minnesota.barley.yield e minnesota.barley.weather, 5 varietà di orzo in 6
località del Minnesota dal 1927 al 1936, con la pioggia di maggio-luglio di ogni località e anno.
Preparati in R come nel capitolo (R/esporta_csv/cap34.R: resa in t/ha, ambiente = località x
anno, pioggia standardizzata xs) e salvati in dati/python/cap34_orzo_pioggia.csv.
Modello: stan/34_regressione_clima.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap34.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap34_orzo_pioggia.csv")
varieta = dat.drop_duplicates("gen_i").sort_values("gen_i")["gen"].to_list()
xe = dat.drop_duplicates("amb_i").sort_values("amb_i")["xs"].to_numpy()   # per ambiente
print(f"{len(dat)} osservazioni, {len(varieta)} varietà, {len(xe)} ambienti")

# --- Riferimento frequentista (come lmer(y ~ 0 + gen + gen:xs + (1 | amb))) ----------------------
mf = smf.mixedlm("y ~ 0 + C(gen) + C(gen):xs", dat, groups="amb").fit(reml=True)
print("Effetti fissi (statsmodels MixedLM, REML):")
print(mf.fe_params.round(4).to_string())

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("34_regressione_clima")
fit = campiona(mod, {"N": len(dat), "G": 5, "E": len(xe), "gen": dat["gen_i"].to_numpy(),
                     "amb": dat["amb_i"].to_numpy(), "x": xe, "y": dat["y"].to_numpy()},
               adapt_delta=0.99)
diagnostica(fit)
rh = fit.summary()["R_hat"].drop("lp__")
print(f"R-hat massimo: {rh.max():.4f} ({rh.idxmax()}) - come nel capitolo (1,02):"
      " b0 si confonde in parte con gli effetti ambiente u_e, che possono assorbire la pioggia")
print(riassunto(fit, ["b0", "tau_b", "beta", "s_e", "quota_clima"]))
beta = fit.stan_variable("beta")
print("P(beta > 0) per varietà:", dict(zip(varieta, np.round((beta > 0).mean(axis=0), 3)
                                           .tolist())))

# --- Grafico: sensibilità alla pioggia per varietà, con intervalli al 50% e al 90% ---------------
q = np.quantile(beta, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
yy = np.arange(5)[::-1]
fig, ax = nuova_figura(16, 9)
ax.axvline(0, color="#bbbbbb", lw=0.6)
ax.hlines(yy, q[0], q[4], color="#aaaaaa", lw=1)
ax.hlines(yy, q[1], q[3], color=COL_DATI, lw=2.5)
ax.plot(q[2], yy, "o", color="white", ms=3, mec=COL_DATI, mew=0.8)
b0 = fit.stan_variable("b0")
ax.axvline(np.median(b0), color=COL_ACCENTO, lw=0.7, ls="--")
ax.text(np.median(b0), 0.5, f" media b0 = {np.median(b0):.2f}", color=COL_ACCENTO, fontsize=8,
        va="center")
ax.text(0.005, 3.5, "barre: intervalli al 50% e al 90%", fontsize=8, color="#888888", ha="left")
ax.set_yticks(yy, varieta)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("resa in più (t/ha) per 1 deviazione standard di pioggia in maggio-luglio")
ax.set_title("Più pioggia, più orzo: le cinque varietà rispondono in modo simile",
             color=COL_DATI)
ax.spines["bottom"].set_bounds(0, q[4].max())
salva_figura(fig, "cap34")
