"""Capitolo 12 - Regressione logistica: germinazione di Orobanche (versione CmdStanPy).

Dati: agridat::crowder.seeds, 2 genotipi di Orobanche aegyptiaca (O73, O75) x 2 estratti
(fagiolo = bean, cetriolo = cucumber), 21 capsule (Crowder, 1978); esportati da R in
dati/python/cap12_crowder_seeds.csv (R/esporta_csv/cap12.R) con le colonne 0/1 di
model.matrix(~ gen * extract).
Modello: stan/12_logistica.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap12.py
"""
import logging

import cmdstanpy
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)
for _h in cmdstanpy.utils.get_logger().handlers:   # solo avvisi, niente messaggi INFO
    _h.setLevel(logging.WARNING)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap12_crowder_seeds.csv")
tot = dat.groupby(["gen", "extract"])[["germ", "n"]].sum()
print((tot["germ"] / tot["n"]).unstack().round(7))

# --- Riferimento frequentista (glm binomiale con interazione) ------------------------------------
dat["non_germ"] = dat["n"] - dat["germ"]
mf = smf.glm("germ + non_germ ~ gen * extract", data=dat, family=sm.families.Binomial()).fit()
print(mf.summary2().tables[1].iloc[:, :4])

# --- Stima con Stan ------------------------------------------------------------------------------
X = dat[["genO75", "extractcucumber", "genO75_extractcucumber"]].to_numpy(float)
mod = modello("12_logistica")
fit = campiona(mod, {"N": len(dat), "K": X.shape[1], "X": X, "n": dat["n"].to_numpy(),
                     "y": dat["germ"].to_numpy()})
diagnostica(fit)
print(riassunto(fit, ["alpha", "beta", "odds_ratio", "p_base"]))

# --- Germinazione attesa nelle 4 combinazioni ----------------------------------------------------
a, b = fit.stan_variable("alpha"), fit.stan_variable("beta")
comb = pd.DataFrame({"O73_fagiolo": expit(a),
                     "O75_fagiolo": expit(a + b[:, 0]),
                     "O73_cetriolo": expit(a + b[:, 1]),
                     "O75_cetriolo": expit(a + b[:, 0] + b[:, 1] + b[:, 2])})
print(comb.quantile([0.025, 0.5, 0.975]).round(2))
print(f"P(interazione positiva) = {np.mean(b[:, 2] > 0):.5f}")

# --- Grafico: proporzioni delle capsule e intervalli delle 4 combinazioni ------------------------
chiavi = [("O73", "bean"), ("O75", "bean"), ("O73", "cucumber"), ("O75", "cucumber")]
nomi = ["O73\nfagiolo", "O75\nfagiolo", "O73\ncetriolo", "O75\ncetriolo"]
rng = np.random.default_rng(1)
fig, ax = nuova_figura()
for j, ((g, e), col) in enumerate(zip(chiavi, comb.columns)):
    sub = dat[(dat["gen"] == g) & (dat["extract"] == e)]
    ax.scatter(j - 0.12 + rng.uniform(-0.04, 0.04, len(sub)), sub["germ"] / sub["n"],
               s=6 + sub["n"] * 0.5, facecolor="none", edgecolor=COL_DATI, lw=0.7)
    q = comb[col].quantile([0.025, 0.5, 0.975]).to_numpy()
    ax.plot([j + 0.12] * 2, [q[0], q[2]], color=COL_ACCENTO, lw=1.2)
    ax.plot(j + 0.12, q[1], "o", color=COL_ACCENTO, ms=5)
ax.text(3.2, comb["O75_cetriolo"].median(), "stima e\nIC 95%", color=COL_ACCENTO, fontsize=8,
        va="center")
ax.text(-0.45, 0.05, "cerchi: capsule\n(area ~ numero di semi)", color=COL_DATI, fontsize=8)
ax.set_xticks(range(4), nomi)
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.5, 3.6)
ax.set_ylim(-0.03, 1.03)
ax.set_ylabel("proporzione di semi germinati")
fig.suptitle("Orobanche: il cetriolo aiuta soprattutto O75,\nma le capsule variano più di quanto dicano gli intervalli",
             x=0.01, ha="left", fontsize=10.5)
ax.spines["bottom"].set_visible(False)
ax.spines["left"].set_position(("outward", 4))
salva_figura(fig, "cap12")
