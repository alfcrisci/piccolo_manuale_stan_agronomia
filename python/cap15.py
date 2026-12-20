"""Capitolo 15 - Analisi di tendenza: trend lineare con errori AR(1) (versione CmdStanPy).

Dati: agridat::nass.wheat, resa media del frumento in Kansas 1970-2011 (USDA-NASS), convertita da
bushel/acro a t/ha (x 0,06725), esportati da R in dati/python/cap15_kansas.csv.
Modello: stan/15_trend_ar1.stan, lo stesso del capitolo (previsione di 5 anni, H = 5).
Uso, dalla cartella del progetto:  python python/cap15.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize_scalar

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap15_kansas.csv")
anno = dat["year"].to_numpy(float)
y = dat["y"].to_numpy(float)
print(f"{len(y)} anni, {anno.min():.0f}-{anno.max():.0f}; resa media {y.mean():.2f} t/ha")

# --- Riferimento frequentista --------------------------------------------------------------------
# lm(y ~ year): ignora l'autocorrelazione
ols = smf.ols("y ~ year", data=dat).fit()
print("lm  (senza AR1): trend", f"{ols.params['year']:.6f}", "ES", f"{ols.bse['year']:.6f}")

# gls(y ~ year, correlation = corAR1(form = ~ year)): REML come nlme, scritto a mano
X = np.column_stack([np.ones_like(anno), anno])
n, p = X.shape
dist = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))


def gls_ar1(phi):
    R = phi ** dist
    Ri = np.linalg.inv(R)
    XtRiX = X.T @ Ri @ X
    beta = np.linalg.solve(XtRiX, X.T @ Ri @ y)
    r = y - X @ beta
    s2 = r @ Ri @ r / (n - p)
    menolog = 0.5 * ((n - p) * np.log(s2) + np.linalg.slogdet(R)[1] + np.linalg.slogdet(XtRiX)[1])
    return menolog, beta, s2 * np.linalg.inv(XtRiX)


phi_hat = minimize_scalar(lambda f: gls_ar1(f)[0], bounds=(-0.99, 0.99), method="bounded").x
_, beta, V = gls_ar1(phi_hat)
print(f"gls (AR1, REML): trend {beta[1]:.6f} ES {np.sqrt(V[1, 1]):.6f}  phi {phi_hat:.3f}")

# --- Stima con Stan ------------------------------------------------------------------------------
H = 5
mod = modello("15_trend_ar1")
fit = campiona(mod, {"T": len(y), "anno": anno, "y": y, "H": H})
diagnostica(fit)
print(riassunto(fit, ["a", "b", "phi", "sigma", "p_trend_positivo"]))
b_dr = fit.stan_variable("b")
print(f"b (t/ha per anno): media {b_dr.mean():.5f}, sd {b_dr.std(ddof=1):.5f}, "
      f"90% [{np.quantile(b_dr, 0.05):.5f}, {np.quantile(b_dr, 0.95):.5f}]")
prev = fit.stan_variable("y_prev")
anni_prev = np.arange(2012, 2012 + H)
tab_prev = pd.DataFrame({"anno": anni_prev, "media": prev.mean(0),
                         "q5": np.quantile(prev, 0.05, axis=0),
                         "q95": np.quantile(prev, 0.95, axis=0)}).round(2)
print("Previsione 2012-2016 (t/ha):")
print(tab_prev.to_string(index=False))

# --- Grafico: dati, trend con banda al 95% e previsione al 90% -----------------------------------
a = fit.stan_variable("a")
b = fit.stan_variable("b")
tc = anno - anno.mean()
trend = a[:, None] + b[:, None] * tc[None, :]
fig, ax = nuova_figura()
ax.fill_between(anno, np.quantile(trend, 0.025, 0), np.quantile(trend, 0.975, 0),
                color="#dddddd", lw=0)
ax.plot(anno, trend.mean(0), color=COL_DATI, lw=1.4)
ax.plot(anno, y, "-o", color="#777777", lw=0.6, ms=2.5)
ax.fill_between(anni_prev, tab_prev["q5"], tab_prev["q95"], color=COL_ACCENTO, alpha=0.18, lw=0)
ax.plot(anni_prev, tab_prev["media"], color=COL_ACCENTO, lw=1.6)
ax.text(1998, 2.02, "trend lineare\n(banda 95%)", color=COL_DATI, fontsize=8.5, va="top")
ax.text(anni_prev[-1], tab_prev["q5"].iloc[-1] - 0.12, "previsione\n2012-16\n(90%)",
        color=COL_ACCENTO, fontsize=8.5, ha="right", va="top")
ax.text(1972, 3.25, f"P(trend > 0) = {np.mean(b > 0):.2f}".replace(".", ","), color=COL_DATI,
        fontsize=8.5)
ax.set_xlabel("anno")
ax.set_ylabel("resa frumento Kansas (t/ha)")
ax.set_title(f"Kansas: +{np.mean(b) * 1000:.0f} kg/ha all'anno, ma la previsione resta larga")
assi_range(ax, [anno.min(), anni_prev.max()],
           [min(y.min(), tab_prev["q5"].min()), max(y.max(), tab_prev["q95"].max())])
salva_figura(fig, "cap15")
