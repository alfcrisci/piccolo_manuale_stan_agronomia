"""Capitolo 1 - Stimare media e deviazione standard (versione CmdStanPy).

Dati: datasets::PlantGrowth, peso secco (g) delle 10 piante testimone (Dobson, 1983),
esportati da R in dati/python/cap01_plantgrowth.csv.
Modello: stan/01_media.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap01.py
"""
import numpy as np
from scipy import stats

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

# --- Dati ----------------------------------------------------------------------------------------
pg = leggi_csv("cap01_plantgrowth.csv")
y = pg.loc[pg["group"] == "ctrl", "weight"].to_numpy()
print(y)

# --- Riferimento frequentista (come mean, sd e t.test in R) --------------------------------------
media, ds = y.mean(), y.std(ddof=1)
ic = stats.t.interval(0.95, df=len(y) - 1, loc=media, scale=stats.sem(y))
print(f"media {media:.3f}  sd {ds:.3f}  IC 95% t-test [{ic[0]:.3f}, {ic[1]:.3f}]")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("01_media")
fit = campiona(mod, {"N": len(y), "y": y, "soglia": 5})
diagnostica(fit)
print(riassunto(fit, ["mu", "sigma", "cv", "p_sopra_soglia"]))
mu = fit.stan_variable("mu")
print("mu, intervallo credibile 95%:", np.round(np.quantile(mu, [0.025, 0.975]), 3))

# --- Controllo grafico: densità dei dati replicati sopra quella osservata (ppc_dens_overlay) -----
yrep = fit.stan_variable("y_rep")
griglia = np.linspace(min(y.min(), yrep[:50].min()), max(y.max(), yrep[:50].max()), 200)
fig, ax = nuova_figura()
for r in yrep[:50]:
    ax.plot(griglia, stats.gaussian_kde(r)(griglia), color="#bbbbbb", lw=0.5)
dens_oss = stats.gaussian_kde(y)(griglia)
ax.plot(griglia, dens_oss, color=COL_DATI, lw=1.6)
ax.text(griglia[np.argmax(dens_oss)], dens_oss.max() * 1.03, "dati osservati", color=COL_DATI,
        ha="center", va="bottom", fontsize=9)
ax.text(griglia[0], ax.get_ylim()[1] * 0.9, "in grigio: 50 repliche\ndalla posteriori",
        color="#888888", ha="left", va="top", fontsize=8.5)
ax.axvline(np.median(mu), color=COL_ACCENTO, lw=0.8)
ax.text(np.median(mu), 0, f" mediana di mu = {np.median(mu):.2f} g", color=COL_ACCENTO,
        fontsize=8.5, va="bottom")
ax.set_xlabel("peso secco (g)")
ax.set_ylabel("densità")
ax.set_title("PlantGrowth, testimone: i dati replicati coprono quelli osservati")
assi_range(ax, griglia, [0, ax.get_ylim()[1]])
salva_figura(fig, "cap01")
