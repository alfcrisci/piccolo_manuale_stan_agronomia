"""Capitolo 38 - Meta-analisi bayesiana di più prove (versione CmdStanPy).

Dati: agridat::omer.sorghum, 18 genotipi di sorgo in 6 ambienti del Sudan, esportati da R in
dati/python/cap38_omer_sorghum.csv (R/esporta_csv/cap38.R). Primo stadio: in ogni ambiente
lm(resa ~ genotipo + replica) e contrasto G13 - G01 con il suo errore standard.
Modello: stan/38_meta_analisi.stan, lo stesso del capitolo (effetti casuali, "eight schools").
Uso, dalla cartella del progetto:  python python/cap38.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import optimize, stats

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati: primo stadio, una stima per prova ------------------------------------------------------
om = leggi_csv("cap38_omer_sorghum.csv")
om["resa"] = om["yield"] / 1000
righe = []
for env, d in om.groupby("env", sort=True):
    m = smf.ols("resa ~ C(gen) + C(rep)", data=d).fit()
    # G01 è il livello di riferimento: il contrasto G13 - G01 è il coefficiente di G13
    nome = "C(gen)[T.G13]"
    righe.append({"env": env, "stima": m.params[nome], "se": m.bse[nome]})
stime = pd.DataFrame(righe)
print(stime.round(4))
controllo = leggi_csv("cap38_stime_r.csv")
print("Differenza massima con le stime di R (emmeans):",
      f"{np.abs(stime['stima'].to_numpy() - controllo['stima'].to_numpy()).max():.2e}")

# --- Riferimento frequentista (come metafor::rma con method = "REML") ----------------------------
y, v = stime["stima"].to_numpy(), stime["se"].to_numpy() ** 2


def reml_negativa(t2):
    w = 1 / (v + t2)
    mu = np.sum(w * y) / np.sum(w)
    return 0.5 * (np.sum(np.log(v + t2)) + np.log(np.sum(w)) + np.sum(w * (y - mu) ** 2))


t2 = optimize.minimize_scalar(reml_negativa, bounds=(0, 10), method="bounded").x
w = 1 / (v + t2)
mu_reml = np.sum(w * y) / np.sum(w)
se_reml = np.sqrt(1 / np.sum(w))
print(f"REML: tau^2 {t2:.4f}  tau {np.sqrt(t2):.4f}  mu {mu_reml:.4f}  se {se_reml:.4f}  "
      f"IC 95% [{mu_reml - 1.96 * se_reml:.4f}, {mu_reml + 1.96 * se_reml:.4f}]")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("38_meta_analisi")
fit = campiona(mod, {"K": len(stime), "stima": y, "se": stime["se"].to_numpy()}, adapt_delta=0.99)
diagnostica(fit)
print(riassunto(fit, ["mu", "tau", "theta", "theta_nuova", "p_positivo", "p_nuova_positiva"]))

# --- Grafico: stime delle singole prove e effetti dopo la meta-analisi ----------------------------
theta = fit.stan_variable("theta")
mu = fit.stan_variable("mu")
col_prova = "#999999"
fig, ax = nuova_figura(16, 10)
K = len(stime)
for k in range(K):
    yk = K - 1 - k
    lo, hi = y[k] - 1.96 * stime["se"][k], y[k] + 1.96 * stime["se"][k]
    ax.plot([lo, hi], [yk + 0.15] * 2, color=col_prova, lw=1.4)
    ax.plot(y[k], yk + 0.15, "o", color=col_prova, ms=4)
    q = np.quantile(theta[:, k], [0.025, 0.975])
    ax.plot(q, [yk - 0.15] * 2, color=COL_ACCENTO, lw=1.4)
    ax.plot(np.median(theta[:, k]), yk - 0.15, "o", color=COL_ACCENTO, ms=4)
ax.axvline(0, color=COL_DATI, lw=0.5)
ax.axvline(np.median(mu), color=COL_ACCENTO, lw=0.8, ls="--")
ax.text(np.median(mu), -0.55, f" media mu = {np.median(mu):.2f} t/ha", color=COL_ACCENTO,
        fontsize=8.5, va="center")
# etichette dirette sulla prova E4, la più incerta
ax.text(y[3] + 1.96 * stime["se"][3] + 0.01, K - 4 + 0.15, "stima della prova ± 1,96 se",
        color=col_prova, fontsize=8, va="center")
ax.text(np.quantile(theta[:, 3], 0.975) + 0.01, K - 4 - 0.15, "dopo la meta-analisi (95%)",
        color=COL_ACCENTO, fontsize=8, va="center")
ax.set_yticks(range(K))
ax.set_yticklabels(stime["env"][::-1])
ax.set_xlabel("vantaggio di G13 su G01 (t/ha)")
ax.set_title("Meta-analisi: le stime incerte si avvicinano alla media")
ax.set_xlim(-0.12, 0.95)
ax.set_ylim(-0.7, K - 0.6)
ax.set_xticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
assi_range(ax, [-0.1, 0.7], [0, K - 1])
salva_figura(fig, "cap38")
