"""Capitolo 17 - Misure ripetute nel tempo (versione CmdStanPy).

Dati: agridat::pederson.lettuce.repeated, peso (g) di 54 piante di lattuga idroponica (3 densità
x 18 piante) misurato 11 volte; esportati da R come matrice piante x giorni in
dati/python/cap17_lattuga_larga.csv (trt_num: T1 = 1, T2 = 2, T3 = 3).
Modello: stan/17_misure_ripetute.stan, lo stesso del capitolo (errori CAR(1) entro pianta).
Uso, dalla cartella del progetto:  python python/cap17.py
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from comune import (COL_TRATT, assi_range, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
larga = leggi_csv("cap17_lattuga_larga.csv")
col_giorni = [c for c in larga.columns if c not in ("plant", "trt", "trt_num")]
giorni = np.array([float(c) for c in col_giorni])
Y = larga[col_giorni].to_numpy(float)                 # 54 piante x 11 date
trt = larga["trt_num"].to_numpy()
P, T = Y.shape
print(f"{P} piante x {T} date; giorni {giorni.astype(int).tolist()}")

# --- Riferimento frequentista: gls(weight ~ trt * factor(day), corCAR1(form = ~ day | plant)) ----
# Non c'è un gls con corCAR1 in statsmodels: REML scritto a mano. Il modello delle medie è saturo
# (una media per trattamento e data) e le piante hanno le stesse date, quindi le stime GLS delle
# medie coincidono con le medie di gruppo e restano da stimare phi e sigma.
D = np.abs(np.subtract.outer(giorni, giorni))
medie = np.vstack([Y[trt == k].mean(0) for k in (1, 2, 3)])
R_res = Y - medie[trt - 1]
n_k = np.bincount(trt)[1:]
N, p = Y.size, 3 * T


def menolog_reml(par):
    phi = 1 / (1 + np.exp(-par[0]))
    R = phi ** D
    Ri = np.linalg.inv(R)
    logdetR = np.linalg.slogdet(R)[1]
    q = np.einsum("pi,ij,pj->", R_res, Ri, R_res)
    s2 = q / (N - p)
    logdet_xvx = np.sum(T * np.log(n_k)) - 3 * logdetR      # log|X' R^-1 X| (a meno di s2)
    return 0.5 * ((N - p) * np.log(s2) + P * logdetR + logdet_xvx), s2


ott = minimize(lambda z: menolog_reml(z)[0], x0=[3.0], method="Nelder-Mead")
phi_gls = 1 / (1 + np.exp(-ott.x[0]))
print(f"gls corCAR1 (REML): Phi {phi_gls:.4f}; sd residua {np.sqrt(menolog_reml(ott.x)[1]):.2f} g")
print("Riferimento R (nlme, dal capitolo): Phi 0.9901416")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("17_misure_ripetute")
fit = campiona(mod, {"P": P, "T": T, "K": 3, "trt": trt, "giorno": giorni, "Y": Y})
diagnostica(fit)
print(riassunto(fit, ["phi", "rho_settimana", "sigma"]))
d = fit.stan_variable("diff_vs_1")                    # draws x 2 x T
prob = pd.DataFrame((d > 0).mean(0), index=["T2", "T3"], columns=giorni.astype(int)).round(2)
print("P(T2 o T3 > T1) per giorno:")
print(prob)

# --- Grafico: medie per trattamento e data con intervalli al 90% ---------------------------------
mu = fit.stan_variable("mu")                          # draws x K x T
colori = dict(zip(("T1", "T2", "T3"), COL_TRATT.values()))
etichette = {"T1": "T1, 9 piante/zattera", "T2": "T2, 18", "T3": "T3, 36"}
fig, ax = nuova_figura()
for k, nome in enumerate(("T1", "T2", "T3")):
    m = mu[:, k, :]
    ax.fill_between(giorni, np.quantile(m, 0.05, 0), np.quantile(m, 0.95, 0),
                    color=colori[nome], alpha=0.12, lw=0)
    ax.plot(giorni, m.mean(0), "-o", color=colori[nome], lw=1.3, ms=3)
    ax.text(giorni[-1] + 0.6, m.mean(0)[-1], etichette[nome], color=colori[nome], fontsize=8.5,
            va="center")
ax.set_xlim(0, giorni[-1] + 9)
ax.set_xlabel("giorno dal 1° dicembre")
ax.set_ylabel("peso medio per pianta (g)")
ax.set_title("Lattuga: le tre densità crescono insieme; T1 davanti solo alla fine")
assi_range(ax, giorni, [mu.mean(0).min(), mu.mean(0).max()])
salva_figura(fig, "cap17")
