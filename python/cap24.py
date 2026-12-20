"""Capitolo 24 - Trend locale lineare (versione CmdStanPy).

Dati: agridat::nass.soybean, resa media della soia in Illinois 1950-2011 (USDA-NASS) in t/ha
(x 0,06725), esportati da R in dati/python/cap24_illinois.csv.
Modello: stan/24_trend_locale.stan (non centrata), lo stesso del capitolo (adapt_delta = 0.99,
previsione di 5 anni). La versione centrata è l'esercizio.
Uso, dalla cartella del progetto:  python python/cap24.py
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap24_illinois.csv")
anno = dat["year"].to_numpy()
y = dat["y"].to_numpy(float)
H = 5
print(f"{len(y)} anni ({anno.min()}-{anno.max()}); resa da {y.min():.2f} a {y.max():.2f} t/ha")

# --- Riferimento frequentista: StructTS(type = "trend") = trend locale lineare con il filtro di
#     Kalman e le varianze per massima verosimiglianza (statsmodels UnobservedComponents).
uc = sm.tsa.UnobservedComponents(y, level="local linear trend").fit(disp=False)
var = dict(zip(uc.model.param_names, uc.params))
print(f"Varianze ML: livello {var['sigma2.level']:.3g}, pendenza {var['sigma2.trend']:.3g}, "
      f"osservazione {var['sigma2.irregular']:.4f}")
print("Riferimento R (StructTS, dal capitolo): level 0.000221, slope 0, epsilon 0.0512")
prev_uc = uc.get_forecast(H)
print("Previsione 2012-2016 (Kalman):", np.round(prev_uc.predicted_mean, 2).tolist())

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("24_trend_locale")
fit = campiona(mod, {"T": len(y), "y": y, "H": H}, adapt_delta=0.99)
diagnostica(fit)
print(riassunto(fit, ["sigma_l", "sigma_s", "sigma", "y_prev"]))
pen = fit.stan_variable("pendenza")
print(f"Pendenza nel 2011: mediana {np.median(pen[:, -1]):.4f} t/ha per anno, "
      f"90% [{np.quantile(pen[:, -1], 0.05):.4f}, {np.quantile(pen[:, -1], 0.95):.4f}]")

# --- Grafico: crescita annua (pendenza) stimata anno per anno, con banda al 90% ------------------
fig, ax = nuova_figura()
lo, hi = np.quantile(pen, 0.05, 0), np.quantile(pen, 0.95, 0)
ax.fill_between(anno, lo, hi, color="#dddddd", lw=0)
ax.plot(anno, np.median(pen, 0), color=COL_DATI, lw=1.5)
ax.axhline(0, color="#888888", lw=0.6)
pend_uc = uc.smoothed_state[1].mean()       # pendenza lisciata dal filtro di Kalman
ax.axhline(pend_uc, color=COL_ACCENTO, lw=0.8, ls="--")
ax.text(1951, np.median(pen, 0)[0] + 0.002, "pendenza a posteriori (mediana, banda 90%)",
        color=COL_DATI, fontsize=8.5, va="bottom")
ax.text(2011, pend_uc - 0.003, "filtro di Kalman (ML): pendenza fissa",
        color=COL_ACCENTO, fontsize=8.5, ha="right", va="top")
ax.set_xlabel("anno")
ax.set_ylabel("crescita annua della resa (t/ha per anno)")
ax.set_title(f"Soia in Illinois: +{np.median(pen) * 1000:.0f} kg/ha all'anno, "
             "quasi costante dal 1950")
assi_range(ax, anno, [min(lo.min(), 0), hi.max()])
salva_figura(fig, "cap24")
