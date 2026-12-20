"""Capitolo 23 - Punto di cambiamento (versione CmdStanPy).

Dati: agridat::nass.corn, resa media del mais in Iowa 1866-2011 (USDA-NASS) convertita in t/ha
(x 0,06277), esportati da R in dati/python/cap23_iowa.csv.
Modello: stan/23_punto_cambiamento.stan, lo stesso del capitolo (due rette che si incontrano
nell'anno cp).
Uso, dalla cartella del progetto:  python python/cap23.py
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap23_iowa.csv")
anno = dat["year"].to_numpy(float)
y = dat["y"].to_numpy(float)
print(f"{len(y)} anni ({anno.min():.0f}-{anno.max():.0f}); resa da {y.min():.2f} a {y.max():.2f} t/ha")


# --- Riferimento frequentista: nls(y ~ a + b1 * pmin(year - cp, 0) + b2 * pmax(year - cp, 0)) ---
def spezzata(t, a, b1, b2, cp):
    return a + b1 * np.minimum(t - cp, 0) + b2 * np.maximum(t - cp, 0)


stime, cov = curve_fit(spezzata, anno, y, p0=[3, 0, 0.1, 1940])
for nome, s, e in zip(["a", "b1", "b2", "cp"], stime, np.sqrt(np.diag(cov))):
    print(f"{nome:3s} {s:12.6f}  (ES {e:.6f})")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("23_punto_cambiamento")
fit = campiona(mod, {"T": len(y), "anno": anno, "y": y})
diagnostica(fit)
print(riassunto(fit, ["cp", "a", "b1", "b2", "cambio_pendenza", "p_rallentamento"]))
cp = fit.stan_variable("cp")
q = np.quantile(cp, [0.025, 0.5, 0.975])
print(f"cp: mediana {q[1]:.1f}, intervallo 95% {q[0]:.1f}-{q[2]:.1f}")
for v in ("b1", "b2"):
    x = fit.stan_variable(v)
    print(f"{v}: media {x.mean():.5f} t/ha per anno, 90% [{np.quantile(x, .05):.5f}, "
          f"{np.quantile(x, .95):.5f}]")
cat = fit.draws(concat_chains=False)[:, :, list(fit.column_names).index("cp")]
print("Medie di cp per catena (catene bloccate?):", np.round(cat.mean(0), 2).tolist())

# --- Grafico: distribuzione a posteriori dell'anno del cambiamento -------------------------------
fig, ax = nuova_figura(16, 8)
ax.hist(cp, bins=60, histtype="stepfilled", color="#cfcfcf", edgecolor=COL_DATI, lw=0.6)
alt = ax.get_ylim()[1]
ax.plot([q[0], q[2]], [alt * 0.03] * 2, color=COL_ACCENTO, lw=2.2, solid_capstyle="butt")
ax.plot(q[1], alt * 0.03, "o", color=COL_ACCENTO, ms=4)
testo = f"mediana {q[1]:.1f}\nintervallo 95%\n{q[0]:.0f}-{q[2]:.0f}".replace(".", ",")
ax.text(q[0] - 0.4, alt * 0.12, testo, color=COL_ACCENTO, fontsize=8.5, ha="right", va="bottom")
ax.axvline(stime[3], color="#888888", lw=0.8, ls="--")
ax.text(cp.min(), alt * 0.95, f"tratteggio: stima nls {stime[3]:.1f}".replace(".", ","),
        color="#888888", fontsize=8.5, va="top")
anni_tick = np.arange(np.ceil(cp.min() / 5) * 5, cp.max(), 5)
ax.set_xticks(anni_tick, [f"{a:.0f}" for a in anni_tick])
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("anno del cambiamento di tendenza")
ax.set_title("Mais in Iowa: la crescita delle rese comincia intorno al 1947")
ax.spines["bottom"].set_bounds(cp.min(), cp.max())
salva_figura(fig, "cap23")
