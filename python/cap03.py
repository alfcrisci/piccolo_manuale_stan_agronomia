"""Capitolo 3 - Regressione robusta con errori Student t (versione CmdStanPy).

Dati: agridat::nass.corn, resa media del mais in Iowa dal 1960 al 2011 (USDA NASS), convertita da
bushel/acro a t/ha; esportati da R in dati/python/cap03_nass_corn_iowa.csv (R/esporta_csv/cap03.R).
Modello: stan/03_regressione_robusta.stan, lo stesso del capitolo (robusta = 0 normale, 1 Student t).
Uso, dalla cartella del progetto:  python python/cap03.py
"""
import logging

import arviz as az
import cmdstanpy
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)
for _h in cmdstanpy.utils.get_logger().handlers:   # solo avvisi, niente messaggi INFO
    _h.setLevel(logging.WARNING)


def loo_fit(fit):
    """LOO-PSIS con arviz a partire dal vettore log_lik del modello."""
    return az.loo(az.from_cmdstanpy(posterior=fit, log_likelihood="log_lik"), pointwise=True)


def confronta_loo(nomi, loos):
    """Come loo::loo_compare: differenza di elpd dal modello migliore ed errore standard."""
    elpd_i = {n: np.asarray(l.elpd_i).ravel() for n, l in zip(nomi, loos)}
    migliore = max(elpd_i, key=lambda n: elpd_i[n].sum())
    righe = []
    for n in sorted(elpd_i, key=lambda n: -elpd_i[n].sum()):
        d = elpd_i[n] - elpd_i[migliore]
        righe.append({"modello": n, "elpd_loo": elpd_i[n].sum(), "elpd_diff": d.sum(),
                      "se_diff": np.sqrt(len(d) * d.var())})
    return pd.DataFrame(righe).set_index("modello").round(1)


# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap03_nass_corn_iowa.csv")
print(dat[["year", "yield", "y"]].describe().round(2))

# --- Riferimento frequentista (lm e MASS::rlm in R) ----------------------------------------------
print("Minimi quadrati (lm):")
print(smf.ols("y ~ year", data=dat).fit().summary2().tables[1].iloc[:, :4])
print("Regressione robusta, stimatore M di Huber (MASS::rlm):")
rlm = sm.RLM(dat["y"], sm.add_constant(dat["year"]), M=sm.robust.norms.HuberT(t=1.345)).fit()
print(pd.DataFrame({"stima": rlm.params, "err.std": rlm.bse}))

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("03_regressione_robusta")
lista = {"N": len(dat), "anno": dat["year"].to_numpy(float), "y": dat["y"].to_numpy(),
         "H": 5, "anno_prev": np.arange(2012, 2017).astype(float)}
fit_n = campiona(mod, {**lista, "robusta": 0})
fit_t = campiona(mod, {**lista, "robusta": 1})
print("Modello normale:"); diagnostica(fit_n)
print(riassunto(fit_n, ["a", "b", "sigma"]))
print("Modello Student t:"); diagnostica(fit_t)
print(riassunto(fit_t, ["a", "b", "sigma", "nu"]))
nu = fit_t.stan_variable("nu")
print("nu: mediana %.1f, intervallo 90%% [%.1f, %.1f]" % (np.median(nu), *np.quantile(nu, [0.05, 0.95])))

loo_n, loo_t = loo_fit(fit_n), loo_fit(fit_t)
print(f"LOO elpd: normale {loo_n.elpd:.1f}, Student t {loo_t.elpd:.1f}")
print(confronta_loo(["normale", "Student t"], [loo_n, loo_t]))

# Gli anni che pesano meno nel modello t
peso = fit_t.stan_variable("peso").mean(axis=0)
tab = pd.DataFrame({"anno": dat["year"], "resa": dat["y"].round(2), "peso": peso.round(2)})
print(tab.sort_values("peso").head(5))

# --- Previsione 2012-2016 ------------------------------------------------------------------------
reali = np.array([137, 165, 178, 192, 203]) * 0.06277      # USDA NASS, 2012-2016
yp = fit_t.stan_variable("y_prev")
prev = pd.DataFrame({"anno": range(2012, 2017), "reale": reali.round(2),
                     "q025": np.quantile(yp, 0.025, axis=0), "q975": np.quantile(yp, 0.975, axis=0)})
print(prev.round(2))

# --- Grafico: rette normale e Student t con il peso di ogni anno ---------------------------------
anni = dat["year"].to_numpy()
griglia = np.linspace(anni.min(), 2016, 100)
fig, ax = nuova_figura()
for fit, col, nome in ((fit_n, "#999999", "errori normali"), (fit_t, COL_ACCENTO, "errori Student t")):
    a, b = fit.stan_variable("a"), fit.stan_variable("b")
    mu = a[:, None] + b[:, None] * (griglia - anni.mean())
    ax.fill_between(griglia, *np.quantile(mu, [0.05, 0.95], axis=0), color=col, alpha=0.15, lw=0)
    ax.plot(griglia, np.median(mu, axis=0), color=col, lw=1.2)
    ax.text(2016.5, np.median(mu[:, -1]) + (0.25 if col == COL_ACCENTO else -0.25), nome,
            color=col, fontsize=8.5, va="center")
ax.scatter(anni, dat["y"], c=peso, cmap="Greys_r", vmin=0, vmax=1.3, s=22, edgecolor=COL_DATI,
           lw=0.5, zorder=3)
for anno, dx, dy in ((1983, -5, -1.2), (1988, 1, -1.7), (1993, 6, -1.0)):
    i = np.where(anni == anno)[0][0]
    ax.annotate(f"{anno}: peso {peso[i]:.2f}".replace(".", ","), (anno, dat["y"].iloc[i]),
                (anno + dx, dat["y"].iloc[i] + dy), fontsize=8, color=COL_DATI,
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.5), ha="center")
ax.scatter(range(2012, 2017), reali, marker="D", s=18, color="#009E73", zorder=3)
ax.text(2012, reali[0] - 0.5, "2012-2016\nreali", color="#009E73", fontsize=8, ha="center", va="top")
ax.text(1960, 12.3, "punti più chiari = peso pieno;\npunti scuri = peso ridotto nel modello t",
        fontsize=8, color="#666666", va="top")
ax.set_xlim(1958, 2024)
ax.set_xlabel("anno")
ax.set_ylabel("resa mais Iowa (t/ha)")
ax.set_title("Mais in Iowa: con la t gli anni di siccità pesano meno e sigma scende")
assi_range(ax, [1960, 2016], [4, 13])
salva_figura(fig, "cap03")
