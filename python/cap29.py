"""Capitolo 29 - Percentuali di malattia: regressione beta (versione CmdStanPy).

Dati: agridat::acorsi.grayleafspot, 36 genotipi di mais in 9 ambienti del Brasile, 2 repliche;
quota di area fogliare colpita da cercosporiosi (Acorsi et al., 2016). Esportati da R
(R/esporta_csv/cap29.R) in dati/python/cap29_grayleafspot.csv, già con la correzione di
Smithson e Verkuilen (colonna y2) e gli indici 1..K di genotipo e ambiente.
Modello: stan/29_beta.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap29.py
"""
import numpy as np
import pandas as pd
from statsmodels.othermod.betareg import BetaModel

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap29_grayleafspot.csv")
n = len(dat)
print(dat["y"].describe().round(5))
print(f"Quota di zeri: {np.mean(dat['y'] == 0):.5f}")
genotipi = dat.drop_duplicates("gen_i").sort_values("gen_i")["gen"].to_list()
# y2 = (y * (n - 1) + 0.5) / n  (Smithson e Verkuilen, 2006): niente 0 e 1 esatti
assert np.allclose(dat["y2"], (dat["y"] * (n - 1) + 0.5) / n)

# --- Riferimento frequentista (come betareg(y2 ~ gen + env)) -------------------------------------
mf = BetaModel.from_formula("y2 ~ C(gen) + C(env)", dat).fit(disp=0)
phi_mf = np.exp(mf.params["precision"])
print(f"betareg (statsmodels BetaModel): phi = {phi_mf:.3f}")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("29_beta")
fit = campiona(mod, {"N": n, "G": len(genotipi), "E": int(dat["env_i"].max()),
                     "gen": dat["gen_i"].to_numpy(), "amb": dat["env_i"].to_numpy(),
                     "y": dat["y2"].to_numpy()},
               adapt_delta=0.95)
diagnostica(fit)
rh = fit.summary()["R_hat"].drop("lp__")
print(f"R-hat massimo: {rh.max():.4f} ({rh.idxmax()})")
print(riassunto(fit, ["alfa", "s_g", "s_e", "phi"]))
sev = fit.stan_variable("severita_gen")
rango = fit.stan_variable("rango")
ris = pd.DataFrame({"genotipo": genotipi, "severita": sev.mean(axis=0),
                    "rango": rango.mean(axis=0),
                    "P_tra_i_primi_5": (rango <= 5).mean(axis=0)})
print("I dieci più resistenti:")
print(ris.sort_values("rango").head(10).round(5).to_string(index=False))

# --- Grafico: severità attesa per ibrido con intervallo al 90% -----------------------------------
ordine = np.argsort(sev.mean(axis=0))[::-1]
q = np.quantile(sev[:, ordine], [0.05, 0.5, 0.95], axis=0) * 100
fig, ax = nuova_figura(16, 14)
yy = np.arange(len(ordine))
ax.hlines(yy, q[0], q[2], color="#999999", lw=1)
ax.plot(q[1], yy, "o", color=COL_DATI, ms=3)
for k in (len(ordine) - 1, len(ordine) - 2, 0):     # due più resistenti e il più colpito
    ax.plot(q[1, k], yy[k], "o", color=COL_ACCENTO, ms=3.5)
ax.set_yticks(yy, [genotipi[i] for i in ordine], fontsize=7)
ax.set_xlabel("area fogliare colpita attesa nell'ambiente tipico (%)")
ax.text(q[2, 0] - 0.5, yy[0] + 1.2, "mediana e intervallo al 90%", fontsize=8,
        color="#888888", ha="right")
ax.set_title(f"{genotipi[ordine[-1]]} e {genotipi[ordine[-2]]} i più resistenti, "
             f"{genotipi[ordine[0]]} di gran lunga il più colpito", color=COL_DATI)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.spines["bottom"].set_bounds(0, np.ceil(q[2].max()))
salva_figura(fig, "cap29")
