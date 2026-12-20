"""Capitolo 14 - Dose-risposta log-logistica: ED50 e potenza relativa (versione CmdStanPy).

Dati: drc::S.alba, sostanza secca (g/vaso) di senape bianca trattata con bentazone o glifosate
a 8 dosi (g/ha), esportati da R in dati/python/cap14_salba.csv (erb: 1 = Bentazone, 2 = Glyphosate).
Modello: stan/14_dose_risposta.stan, lo stesso del capitolo (LL.4 con c e d comuni, b ed e
specifici per erbicida).
Uso, dalla cartella del progetto:  python python/cap14.py
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap14_salba.csv")
print(dat.groupby("Herbicide")["DryMatter"].describe().round(2))
erb = dat["erb"].to_numpy()          # 1 = Bentazone, 2 = Glyphosate (ordine alfabetico di R)
dose = dat["Dose"].to_numpy(float)
y = dat["DryMatter"].to_numpy(float)


# --- Riferimento frequentista (come drm(..., fct = LL.4(), pmodels = ...) ed EDcomp in R) ------
def ll4(X, b1, b2, c, d, e1, e2):
    x, h = X
    b = np.where(h == 1, b1, b2)
    e = np.where(h == 1, e1, e2)
    return c + (d - c) / (1 + (x / e) ** b)


p0 = [2, 2, 0.5, 4, 30, 60]
stime, cov = curve_fit(ll4, (dose, erb), y, p0=p0)
es = np.sqrt(np.diag(cov))
for nome, s, e in zip(["b:Bentazone", "b:Glyphosate", "c", "d", "e:Bentazone", "e:Glyphosate"],
                      stime, es):
    print(f"{nome:14s} {s:9.3f}  (ES {e:.3f})")
res = y - ll4((dose, erb), *stime)
print(f"errore standard residuo {np.sqrt(np.sum(res**2) / (len(y) - 6)):.4f}")
# rapporto ED50 Bentazone/Glyphosate con il metodo delta (come EDcomp)
r = stime[4] / stime[5]
g = np.zeros(6)
g[4], g[5] = 1 / stime[5], -stime[4] / stime[5] ** 2
print(f"EDcomp Bentazone/Glyphosate 50/50: {r:.4f} (ES {np.sqrt(g @ cov @ g):.4f})")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("14_dose_risposta")
fit = campiona(mod, {"N": len(y), "H": 2, "erb": erb, "dose": dose, "y": y})
diagnostica(fit)
print(riassunto(fit, ["b", "c", "d", "e", "ED90", "potenza_relativa"]))
pr = fit.stan_variable("potenza_relativa")
print(f"P(bentazone più potente del glifosate) = P(potenza relativa > 1) = {np.mean(pr > 1):.3f}")

# --- Grafico: distribuzione a posteriori della potenza relativa ----------------------------------
q = np.quantile(pr, [0.025, 0.5, 0.975])
fig, ax = nuova_figura(16, 8)
ax.hist(pr, bins=70, histtype="stepfilled", color="#cfcfcf", edgecolor=COL_DATI, lw=0.6)
ax.axvline(1, color="#888888", lw=0.8, ls="--")
ax.text(1.02, ax.get_ylim()[1] * 0.95, "1 = stessa potenza", color="#888888", fontsize=8.5,
        va="top")
alt = ax.get_ylim()[1]
ax.plot([q[0], q[2]], [alt * 0.03] * 2, color=COL_ACCENTO, lw=2.2, solid_capstyle="butt")
ax.plot(q[1], alt * 0.03, "o", color=COL_ACCENTO, ms=4)
ax.text(q[0] - 0.08, alt * 0.22, f"mediana {q[1]:.2f}\nIC 95% {q[0]:.2f}–{q[2]:.2f}".replace(".", ","),
        color=COL_ACCENTO, fontsize=8.5, va="center", ha="right")
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("potenza relativa (ED50 glifosate / ED50 bentazone)")
ax.set_title("S.alba: il bentazone è circa 2,3 volte più potente del glifosate")
assi_range(ax, [1, pr.max()], [0, alt])
salva_figura(fig, "cap14")
