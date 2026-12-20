"""Capitolo 22 - Trend non lineare con spline penalizzate (versione CmdStanPy).

Dati: agridat::nass.wheat, resa media del frumento in Kansas 1866-2011 in t/ha, esportati da R in
dati/python/cap22_kansas_base.csv insieme alla base B-spline del capitolo
(splines::bs(year, df = 15, degree = 3, intercept = TRUE), colonne B1..B15).
Modello: stan/22_spline.stan, lo stesso del capitolo (P-spline bayesiana; adapt_delta = 0.95).
Uso, dalla cartella del progetto:  python python/cap22.py
"""
import numpy as np
import pandas as pd

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap22_kansas_base.csv")
anno = dat["year"].to_numpy()
y = dat["y"].to_numpy(float)
Bmat = dat[[f"B{k}" for k in range(1, 16)]].to_numpy(float)
print(f"{len(y)} anni ({anno.min()}-{anno.max()}), base B-spline {Bmat.shape[1]} funzioni")

# --- Riferimento frequentista ---------------------------------------------------------------------
# mgcv::gam(y ~ s(year, k = 15)) non ha un equivalente diretto in statsmodels. Equivalente
# ragionevole: P-spline frequentista sulla stessa base, penalità sulle differenze seconde dei
# coefficienti, lisciatura scelta con la validazione incrociata generalizzata (GCV) come in mgcv.
D2 = np.diff(np.eye(Bmat.shape[1]), n=2, axis=0)
P = D2.T @ D2


def pspline(lam):
    H = Bmat @ np.linalg.solve(Bmat.T @ Bmat + lam * P, Bmat.T)
    f = H @ y
    edf = np.trace(H)
    gcv = len(y) * np.sum((y - f) ** 2) / (len(y) - edf) ** 2
    return f, edf, gcv


griglia = 10 ** np.linspace(-3, 4, 200)
lam = griglia[np.argmin([pspline(l)[2] for l in griglia])]
f_freq, edf, _ = pspline(lam)
sd_res = np.sqrt(np.sum((y - f_freq) ** 2) / (len(y) - edf))
print(f"P-spline con GCV: lambda {lam:.3g}, gradi di libertà effettivi {edf:.1f}, "
      f"sd residua {sd_res:.3f} t/ha")
print("Riferimento R (mgcv::gam, dal capitolo): sd residua circa 0,27 t/ha")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("22_spline")
fit = campiona(mod, {"T": len(y), "K": Bmat.shape[1], "Bmat": Bmat, "y": y}, adapt_delta=0.95)
diagnostica(fit)
print(riassunto(fit, ["tau", "sigma"]))
mu = fit.stan_variable("mu")
inc = fit.stan_variable("incremento")
p_crescita = (inc > 0.01).mean(0)              # P(aumento > 0,01 t/ha all'anno)
sopra = anno[1:][p_crescita > 0.9]
print(f"Anni con P(crescita > 0,01 t/ha/anno) > 0,9: {sopra.min()}-{sopra.max()}"
      if sopra.size else "Nessun anno con P > 0,9")
for a in (1900, 1930, 1940, 1950, 1960, 1970, 1990, 2010):
    print(f"  {a}: P(crescita > 0,01) = {p_crescita[anno[1:] == a][0]:.2f}")

# --- Grafico: dati, curva a posteriori con banda al 95% e curva frequentista ---------------------
fig, ax = nuova_figura()
ax.fill_between(anno, np.quantile(mu, 0.025, 0), np.quantile(mu, 0.975, 0), color="#dddddd",
                lw=0)
ax.plot(anno, y, "o", color="#888888", ms=2.5, mew=0)
ax.plot(anno, mu.mean(0), color=COL_DATI, lw=1.5)
ax.plot(anno, f_freq, color=COL_ACCENTO, lw=0.8, ls="--")
ax.text(1880, 1.45, "P-spline bayesiana, 15 basi\n(banda 95%)", color=COL_DATI, fontsize=8.5)
ax.text(1985, 1.2, "P-spline con GCV\n(tratteggio)", color=COL_ACCENTO, fontsize=8.5)
ax.set_xlabel("anno")
ax.set_ylabel("resa frumento Kansas (t/ha)")
ax.set_title("Kansas, 1866-2011: resa ferma per 70 anni, poi la crescita dagli anni '40")
assi_range(ax, anno, y)
salva_figura(fig, "cap22")
