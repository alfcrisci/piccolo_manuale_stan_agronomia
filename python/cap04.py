"""Capitolo 4 - Regressione lineare: resa e azoto (versione CmdStanPy).

Dati: agridat::lasrosas.corn, mais a Las Rosas (Argentina) nel 1999: 1738 punti di mappa di resa
(q/ha) con la dose di azoto (kg/ha); esportati da R in dati/python/cap04_lasrosas_1999.csv
(R/esporta_csv/cap04.R).
Modello: stan/04_regressione.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap04.py
"""
import logging

import cmdstanpy
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)
for _h in cmdstanpy.utils.get_logger().handlers:   # solo avvisi, niente messaggi INFO
    _h.setLevel(logging.WARNING)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap04_lasrosas_1999.csv")
print(f"{len(dat)} punti; azoto da {dat['nitro'].min()} a {dat['nitro'].max()} kg/ha")

# --- Riferimento frequentista (lm in R) ----------------------------------------------------------
ols = smf.ols("Q('yield') ~ nitro", data=dat).fit()
print(ols.summary2().tables[1].iloc[:, :4])
print(f"sigma residua (lm): {np.sqrt(ols.scale):.2f} q/ha")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("04_regressione")
fit = campiona(mod, {"N": len(dat), "x": dat["nitro"].to_numpy(float), "y": dat["yield"].to_numpy()})
diagnostica(fit)
print(riassunto(fit, ["a", "b", "sigma", "resa_100"]))

# Il modello riproduce i dati? (ppc_dens_overlay): asimmetria osservata e replicata
yrep = fit.stan_variable("y_rep")
print(f"asimmetria dei dati {stats.skew(dat['yield']):.2f}; "
      f"nelle repliche: da {np.quantile(stats.skew(yrep[:50], axis=1), 0.05):.2f} "
      f"a {np.quantile(stats.skew(yrep[:50], axis=1), 0.95):.2f} (la normale non ha la coda verso il basso)")

# --- Grafico: 1738 punti e retta con intervallo --------------------------------------------------
x, y = dat["nitro"].to_numpy(), dat["yield"].to_numpy()
a, b = fit.stan_variable("a"), fit.stan_variable("b")
griglia = np.linspace(x.min(), x.max(), 100)
mu = a[:, None] + b[:, None] * griglia
rng = np.random.default_rng(1)
fig, ax = nuova_figura()
ax.scatter(x + rng.uniform(-1.2, 1.2, len(x)), y, s=2, color=COL_DATI, alpha=0.3, lw=0)
ax.fill_between(griglia, *np.quantile(mu, [0.025, 0.975], axis=0), color=COL_ACCENTO, alpha=0.3, lw=0)
ax.plot(griglia, np.median(mu, axis=0), color=COL_ACCENTO, lw=1.4)
ax.text(griglia[-1] + 2, np.median(mu[:, -1]),
        f"+{np.median(b):.3f} q/ha\nper kg di N".replace(".", ","), color=COL_ACCENTO,
        fontsize=8.5, va="center")
ax.set_xlim(-3, 150)
ax.set_xlabel("azoto (kg/ha)")
ax.set_ylabel("resa (q/ha)")
ax.set_title("Resa e azoto: 1738 punti, retta quasi senza incertezza")
assi_range(ax, x, y)
salva_figura(fig, "cap04")
