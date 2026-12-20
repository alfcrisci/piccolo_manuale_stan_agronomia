"""Capitolo 2 - Proporzione binomiale: germinazione dei semi (versione CmdStanPy).

Dati: agridat::crowder.seeds, germinazione di semi di Orobanche aegyptiaca con estratto di fagiolo
(bean) o di cetriolo (cucumber), 21 capsule (Crowder, 1978); esportati da R in
dati/python/cap02_crowder_seeds.csv (R/esporta_csv/cap02.R).
Modello: stan/02_binomiale.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap02.py
"""
import logging

import cmdstanpy
import numpy as np
import pandas as pd
from scipy import stats

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)
for _h in cmdstanpy.utils.get_logger().handlers:   # solo avvisi, niente messaggi INFO
    _h.setLevel(logging.WARNING)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap02_crowder_seeds.csv")
print(dat)
# lotto: 1 = bean (fagiolo), 2 = cucumber (cetriolo), ordine alfabetico dei livelli come in R

# --- Riferimento frequentista (come prop.test in R, con correzione di continuità) ----------------
tot = dat.groupby("extract")[["germ", "n"]].sum()
x, n = tot["germ"].to_numpy(), tot["n"].to_numpy()
p_oss = x / n
# chi-quadro con correzione di Yates, come prop.test
ptot = x.sum() / n.sum()
att = np.array([n * ptot, n * (1 - ptot)])
oss = np.array([x, n - x])
chi2 = np.sum((np.abs(oss - att) - 0.5) ** 2 / att)
pval = stats.chi2.sf(chi2, 1)
d = p_oss[0] - p_oss[1]
yates = 0.5 * (1 / n[0] + 1 / n[1])
se = np.sqrt(np.sum(p_oss * (1 - p_oss) / n))
ic = (d - 1.96 * se - yates, d + 1.96 * se + yates)
print(f"proporzioni: bean {p_oss[0]:.4f}  cucumber {p_oss[1]:.4f}")
print(f"X-squared = {chi2:.3f}, p-value = {pval:.3g}; IC 95% di p1 - p2 [{ic[0]:.4f}, {ic[1]:.4f}]")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("02_binomiale")
fit = campiona(mod, {"N": len(dat), "L": 2, "lotto": dat["lotto"].to_numpy(),
                     "n": dat["n"].to_numpy(), "y": dat["germ"].to_numpy(), "soglia": 0.5})
diagnostica(fit)
print(riassunto(fit, ["p", "diff", "p_gruppo2_meglio", "p_sopra_soglia"]))

# --- Grafico: posteriori della germinazione per estratto -----------------------------------------
p = fit.stan_variable("p")
fig, ax = nuova_figura()
nomi = ["estratto di fagiolo", "estratto di cetriolo"]
colori = [COL_DATI, COL_ACCENTO]
for k in range(2):
    h, b, _ = ax.hist(p[:, k], bins=60, histtype="stepfilled", color=colori[k], alpha=0.25,
                      density=True)
    ax.hist(p[:, k], bins=b, histtype="step", color=colori[k], lw=1, density=True)
    ax.text(np.median(p[:, k]), h.max() * 1.04, f"{nomi[k]}\nmediana {np.median(p[:, k]):.2f}".replace(".", ","),
            ha="center", va="bottom", color=colori[k], fontsize=9)
ax.text(0.5, ax.get_ylim()[1] * 0.5,
        f"P(cetriolo > fagiolo) = {fit.stan_variable('p_gruppo2_meglio').mean():.2f}".replace(".", ","),
        ha="center", color=COL_DATI, fontsize=9)
ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("probabilità di germinazione")
ax.set_title("crowder.seeds: il cetriolo stimola la germinazione molto più del fagiolo")
ax.spines["bottom"].set_position(("outward", 4))
salva_figura(fig, "cap02")
