"""Capitolo 32 - Tempo alla germinazione con dati censurati (versione CmdStanPy).

Dati: drc::chickweed, germinazione di Stellaria media: 200 semi controllati a intervalli, per
ogni intervallo il numero di semi germinati; l'ultimo intervallo (fine = Inf) raccoglie i semi
non germinati a fine prova. Esportati da R (R/esporta_csv/cap32.R) in dati/python/cap32_chickweed.csv.
Modello: stan/32_germinazione_tempo.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap32.py
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from statsmodels.tools.numdiff import approx_hess

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
cw = leggi_csv("cap32_chickweed.csv")
print(cw.to_string())
n_semi = cw["count"].sum()
print("Semi in tutto:", n_semi)

# --- Riferimento frequentista (come drm(count ~ start + end, fct = LL.3(), type = "event")) -------
# drc non esiste in Python: si scrive la stessa verosimiglianza per eventi e la si massimizza.
# LL.3: F(t) = d / (1 + exp(b (log t - log e))), con b < 0; ultimo intervallo aperto.
def neg_loglik(par):
    b, d, e = par
    if not (0 < d < 1 and e > 0):
        return np.inf
    F = lambda t: np.where(t > 0, d / (1 + np.exp(b * (np.log(np.maximum(t, 1e-12))
                                                       - np.log(e)))), 0.0)
    F0, F1 = F(cw["start"].to_numpy()), F(np.minimum(cw["end"].to_numpy(), 1e12))
    pr = np.where(np.isinf(cw["end"]), 1 - F0, F1 - F0)
    return -np.sum(cw["count"] * np.log(pr + 1e-300))


ml = minimize(neg_loglik, x0=[-10, 0.2, 190], method="Nelder-Mead",
              options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000})
es = np.sqrt(np.diag(np.linalg.inv(approx_hess(ml.x, neg_loglik))))
print("Massima verosimiglianza, log-logistica a 3 parametri (come drm LL.3):")
print(pd.DataFrame({"stima": ml.x, "es": es}, index=["b", "d", "e"]).round(5))

# --- Stima con Stan ------------------------------------------------------------------------------
fine = cw["end"].to_numpy().copy()
fine[np.isinf(fine)] = 0                   # ignorato per l'ultimo intervallo aperto
mod = modello("32_germinazione_tempo")
fit = campiona(mod, {"K": len(cw), "inizio": cw["start"].to_numpy(), "fine": fine,
                     "conteggio": cw["count"].to_numpy(), "ultimo_aperto": 1})
diagnostica(fit)
print(riassunto(fit, ["p", "t50", "b", "t10", "t90"]))

# --- Grafico: curva di germinazione con banda al 95% e cumulata osservata ------------------------
p, t50, b = (fit.stan_variable(v) for v in ("p", "t50", "b"))
tt = np.arange(1, 301, 2.0)
cur = p[:, None] / (1 + (tt[None, :] / t50[:, None]) ** (-b[:, None]))
lo, hi = np.quantile(cur, [0.025, 0.975], axis=0)
fig, ax = nuova_figura()
ax.fill_between(tt, lo * 100, hi * 100, color=COL_ACCENTO, alpha=0.15, lw=0)
ax.plot(tt, cur.mean(axis=0) * 100, color=COL_ACCENTO, lw=1.6)
fin = cw["end"].to_numpy()[:-1]
cum = np.cumsum(cw["count"].to_numpy()[:-1]) / n_semi * 100
ax.step(fin, cum, where="post", color=COL_DATI, lw=1)
ax.text(285, cur.mean(axis=0)[-1] * 100 + 1.2, "modello\n(banda al 95%)", color=COL_ACCENTO,
        fontsize=8, ha="right", va="bottom")
ax.text(232, cum[-1] - 1.5, "germinati osservati (cumulata)", color=COL_DATI, fontsize=8,
        ha="left", va="top")
ax.annotate(f"t50 = {np.median(t50):.0f} ore", (np.median(t50), np.median(p) * 50),
            xytext=(-60, 10), textcoords="offset points", fontsize=8, color="#666666",
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5))
ax.set_xlabel("tempo dall'inizio della prova (ore)")
ax.set_ylabel("semi germinati (%)")
ax.set_title(f"Germina solo il {np.mean(p) * 100:.0f}% dei semi di Stellaria, quasi tutti "
             "tra 175 e 220 ore", color=COL_DATI)
assi_range(ax, tt, [0, hi.max() * 100])
salva_figura(fig, "cap32")
