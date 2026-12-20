"""Capitolo 6 - ANOVA a una via (versione CmdStanPy).

Dati: agricolae::sweetpotato, resa di patata dolce (t/ha) con 4 trattamenti virali e 3 repliche
(oo = piante sane, cc = CSV, fc = FMV + CSV, ff = FMV); esportati da R in
dati/python/cap06_sweetpotato.csv (R/esporta_csv/cap06.R), con l'indice g = 1..4 nell'ordine
oo, cc, fc, ff (le piante sane come riferimento, come nel capitolo).
Modello: stan/06_anova_una_via.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap06.py
"""
import logging

import cmdstanpy
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)
for _h in cmdstanpy.utils.get_logger().handlers:   # solo avvisi, niente messaggi INFO
    _h.setLevel(logging.WARNING)

LIVELLI = ["oo", "cc", "fc", "ff"]

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap06_sweetpotato.csv")
dat["virus"] = pd.Categorical(dat["virus"], categories=LIVELLI)
print(dat)

# --- Riferimento frequentista (anova(lm) ed emmeans trt.vs.ctrl in R) -----------------------------
mf = smf.ols("Q('yield') ~ virus", data=dat).fit()
print(sm.stats.anova_lm(mf))
gruppi = [dat.loc[dat["virus"] == v, "yield"].to_numpy() for v in LIVELLI]
dun = stats.dunnett(*gruppi[1:], control=gruppi[0])
for v, g, p in zip(LIVELLI[1:], gruppi[1:], dun.pvalue):
    print(f"{v} - oo: {g.mean() - gruppi[0].mean():8.3f}   p (Dunnett) = {p:.4f}")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("06_anova_una_via")
fit = campiona(mod, {"N": len(dat), "J": 4, "g": dat["g"].to_numpy(), "y": dat["yield"].to_numpy()})
diagnostica(fit)
print(riassunto(fit, ["mu", "sigma", "diff_vs_testimone"]))
d = fit.stan_variable("diff_vs_testimone")
print("P(perdita > 10 t/ha rispetto alle piante sane):")
print(pd.Series((d < -10).mean(axis=0), index=["cc", "fc", "ff"]).round(4))

# --- Grafico: dati e medie a posteriori per trattamento ------------------------------------------
nomi = {"oo": "sane (oo)", "cc": "CSV (cc)", "fc": "FMV + CSV (fc)", "ff": "FMV (ff)"}
mu = fit.stan_variable("mu")
fig, ax = nuova_figura()
for j, v in enumerate(LIVELLI):
    q = np.quantile(mu[:, j], [0.025, 0.5, 0.975])
    col = COL_ACCENTO if j > 0 and (d[:, j - 1] < -10).mean() > 0.5 else COL_DATI
    ax.plot([j + 0.12] * 2, [q[0], q[2]], color=col, lw=1)
    ax.plot(j + 0.12, q[1], "o", color=col, ms=5)
    ax.scatter(np.full(3, j - 0.08), gruppi[j], s=14, facecolor="none", edgecolor=COL_DATI, lw=0.8)
    if j > 0:
        ax.text(j + 0.2, q[1], f"P(perdita > 10) = {(d[:, j - 1] < -10).mean():.2f}".replace(".", ","),
                fontsize=8, color=col, va="center")
ax.text(0.2, np.median(mu[:, 0]), "media e IC 95%", fontsize=8, color=COL_DATI, va="center")
ax.text(-0.15, gruppi[0].min() - 1, "dati", fontsize=8, color=COL_DATI, ha="right", va="top")
ax.set_xticks(range(4), [nomi[v] for v in LIVELLI])
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.5, 4)
ax.set_ylabel("resa (t/ha)")
ax.set_title("Patata dolce: FMV + CSV toglie due terzi della resa, FMV da solo non la riduce")
ax.spines["bottom"].set_visible(False)
ax.spines["left"].set_position(("outward", 4))
salva_figura(fig, "cap06")
