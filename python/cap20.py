"""Capitolo 20 - Dose-risposta non lineare mista (versione CmdStanPy).

Dati: drc::spinach, solo bentazone: attività fotosintetica (SLOPE) di cloroplasti di spinacio in
3 saggi indipendenti, 7 dosi, 3 repliche; esportati da R in dati/python/cap20_spinach.csv.
Modello: stan/20_dose_risposta_mista.stan, lo stesso del capitolo (ED50 e asintoto superiore
casuali tra saggi; adapt_delta = 0.99).
Uso, dalla cartella del progetto:  python python/cap20.py
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from comune import (COL_TRATT, campiona, diagnostica, leggi_csv, modello, nuova_figura,
                    riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap20_spinach.csv")
esp = dat["CURVE"].to_numpy()
dose = dat["DOSE"].to_numpy(float)
y = dat["SLOPE"].to_numpy(float)
print(dat.groupby(["CURVE", "DOSE"])["SLOPE"].mean().unstack(0).round(3))


# --- Riferimento frequentista: drm(..., LL.4(), pmodels = list(~1, ~1, ~CURVE-1, ~CURVE-1)) -----
def ll4(X, b, c, d1, d2, d3, e1, e2, e3):
    x, k = X[0], np.asarray(X[1]).astype(int) - 1    # curve_fit passa tutto come float
    d = np.array([d1, d2, d3])[k]
    e = np.array([e1, e2, e3])[k]
    return c + (d - c) / (1 + (x / e) ** b)


stime, cov = curve_fit(ll4, (dose, esp), y, p0=[0.6, 0.1, 1.8, 0.9, 1.1, 1.5, 1, 1.7])
es = np.sqrt(np.diag(cov))
print("ED50 per saggio (curve_fit, come ED(mf, 50)):")
for k in range(3):
    print(f"  e:{k + 1}:50  {stime[5 + k]:.5f}  (ES {es[5 + k]:.5f})")
print(f"pendenza comune b {stime[0]:.3f}, asintoto inferiore c {stime[1]:.3f}")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("20_dose_risposta_mista")
fit = campiona(mod, {"N": len(y), "E": 3, "esp": esp, "dose": dose, "y": y}, adapt_delta=0.99)
diagnostica(fit)
print(riassunto(fit, ["b", "c", "ED50_medio", "tau_e", "d0", "tau_d", "e_esp", "d_esp",
                      "ED50_nuovo"]))
nuovo = fit.stan_variable("ED50_nuovo")
print("ED50 in un nuovo saggio, intervallo 90%:", np.round(np.quantile(nuovo, [0.05, 0.95]), 2))

# --- Grafico: una curva per saggio (mediana a posteriori) con i dati -----------------------------
b, c = fit.stan_variable("b"), fit.stan_variable("c")
e_esp, d_esp = fit.stan_variable("e_esp"), fit.stan_variable("d_esp")
X0 = 0.03                                   # posizione della dose zero sull'asse logaritmico
xx = np.exp(np.linspace(np.log(0.05), np.log(dose.max()), 100))
colori = list(COL_TRATT.values())
fig, ax = nuova_figura()
for k in range(3):
    sel = esp == k + 1
    xd = np.where(dose[sel] == 0, X0, dose[sel])
    ax.plot(xd, y[sel], "o", color=colori[k], alpha=0.6, ms=3.5, mew=0)
    curve = c[:, None] + (d_esp[:, k, None] - c[:, None]) / (
        1 + (xx[None, :] / e_esp[:, k, None]) ** b[:, None])
    med = np.median(curve, axis=0)
    ax.plot(xx, med, color=colori[k], lw=1.4)
    sopra = k != 1                          # l'etichetta del saggio 2 va sotto la sua curva
    ax.text(0.055, med[0] + (0.05 if sopra else -0.2),
            f"saggio {k + 1}: ED50 {np.median(e_esp[:, k]):.2f}".replace(".", ","),
            color=colori[k], fontsize=8.5, va="bottom" if sopra else "top")
ax.set_xscale("log")
ax.set_xticks([X0, 0.1, 1, 10, 100], ["0", "0,1", "1", "10", "100"])
ax.set_xlabel("dose di bentazone (µmol/l, scala log)")
ax.set_ylabel("attività fotosintetica (SLOPE)")
ax.set_title("Spinacio: tre saggi con attività diverse, ED50 simili (1,2-1,7 µmol/l)")
ax.spines["left"].set_bounds(y.min(), y.max())
salva_figura(fig, "cap20")
