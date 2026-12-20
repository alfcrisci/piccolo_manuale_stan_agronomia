"""Capitolo 13 - Conteggi: Poisson e binomiale negativa (versione CmdStanPy).

Dati: datasets::InsectSprays, insetti contati in 12 parcelle per ciascuno di 6 insetticidi
(Beall, 1942); esportati da R in dati/python/cap13_insectsprays.csv (R/esporta_csv/cap13.R) con
l'indice g = 1..6 (A..F).
Modelli: stan/13_poisson.stan e stan/13_negbin.stan, gli stessi del capitolo.
Uso, dalla cartella del progetto:  python python/cap13.py
"""
import logging
import warnings

import cmdstanpy
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)
for _h in cmdstanpy.utils.get_logger().handlers:   # solo avvisi, niente messaggi INFO
    _h.setLevel(logging.WARNING)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap13_insectsprays.csv")
spray = sorted(dat["spray"].unique())
print(dat.groupby("spray")["count"].agg(media="mean", varianza="var").round(4))

# --- Riferimento frequentista (glm Poisson e MASS::glm.nb) ---------------------------------------
pois = smf.glm("count ~ spray", data=dat, family=sm.families.Poisson()).fit()
print("Poisson (glm):"); print(pois.summary2().tables[1].iloc[:, :4])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    nb = smf.negativebinomial("count ~ spray", data=dat).fit(disp=False, maxiter=200)
print("Binomiale negativa (glm.nb):"); print(nb.summary2().tables[1].iloc[:-1, :4])
print(f"theta di glm.nb (= 1 / alpha di statsmodels): {1 / nb.params['alpha']:.1f}")
print(f"rapporto C / A con glm.nb: {np.exp(nb.params['spray[T.C]']):.3f}")

# --- Stima con Stan ------------------------------------------------------------------------------
lista = {"N": len(dat), "J": 6, "g": dat["g"].to_numpy(), "y": dat["count"].to_numpy()}
fit_p = campiona(modello("13_poisson"), lista)
fit_nb = campiona(modello("13_negbin"), lista)
print("Poisson:"); diagnostica(fit_p)
print(riassunto(fit_p, "lambda"))
print("Binomiale negativa:"); diagnostica(fit_nb)
print(riassunto(fit_nb, ["lambda", "phi", "rapporto_vs_1"]))
phi = fit_nb.stan_variable("phi")
print("phi: mediana %.1f, intervallo 90%% [%.1f, %.1f]" % (np.median(phi), *np.quantile(phi, [0.05, 0.95])))
rapp = fit_nb.stan_variable("rapporto_vs_1")
print(f"P(C riduce gli insetti di almeno l'80% rispetto ad A) = {np.mean(rapp[:, 1] < 0.2):.3f}")

# --- Il modello riproduce la variabilità dei dati? (ppc_stat_grouped, stat = "var") ---------------
righe = []
for nome, fit in (("Poisson", fit_p), ("BinNeg", fit_nb)):
    yrep = fit.stan_variable("y_rep")
    for j, s in enumerate(spray):
        sel = (dat["g"] == j + 1).to_numpy()
        v_rep = yrep[:, sel].var(axis=1, ddof=1)
        v_oss = dat.loc[sel, "count"].var()
        righe.append({"modello": nome, "spray": s, "var_oss": v_oss,
                      "var_rep_q05": np.quantile(v_rep, 0.05), "var_rep_q95": np.quantile(v_rep, 0.95),
                      "P(var_rep >= var_oss)": np.mean(v_rep >= v_oss)})
print(pd.DataFrame(righe).round(2).to_string(index=False))

# --- Grafico: conteggi per parcella e media attesa con la binomiale negativa ---------------------
lam = fit_nb.stan_variable("lambda")
rng = np.random.default_rng(1)
fig, ax = nuova_figura()
for j, s in enumerate(spray):
    y = dat.loc[dat["g"] == j + 1, "count"].to_numpy()
    ax.scatter(j - 0.12 + rng.uniform(-0.05, 0.05, len(y)), y, s=10, facecolor="none",
               edgecolor=COL_DATI, lw=0.7)
    q = np.quantile(lam[:, j], [0.05, 0.5, 0.95])
    col = COL_ACCENTO if q[2] < 7 else COL_DATI
    ax.plot([j + 0.12] * 2, [q[0], q[2]], color=col, lw=1.3)
    ax.plot(j + 0.12, q[1], "o", color=col, ms=5)
ax.text(2.25, 8.3, "C, D, E: meno di un terzo\ndegli insetti di A, B, F",
        color=COL_ACCENTO, fontsize=8.5)
ax.text(0.22, np.median(lam[:, 0]), "media attesa\n(IC 90%)", color=COL_DATI, fontsize=8, va="center")
ax.set_xticks(range(6), spray)
ax.tick_params(axis="x", length=0)
ax.set_xlabel("insetticida")
ax.set_ylabel("insetti per parcella")
ax.set_title("InsectSprays: tre insetticidi abbattono le popolazioni (binomiale negativa)")
ax.spines["bottom"].set_visible(False)
ax.spines["left"].set_position(("outward", 4))
salva_figura(fig, "cap13")
