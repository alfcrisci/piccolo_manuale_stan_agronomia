"""Capitolo 18 - Regressione logistica mista (versione CmdStanPy).

Dati: agridat::crowder.seeds, germinazione di Orobanche in 21 capsule (2 genotipi x 2 estratti),
esportati da R in dati/python/cap18_crowder.csv (trt_num = as.integer(interaction(gen, extract)):
1 = O73.bean, 2 = O75.bean, 3 = O73.cucumber, 4 = O75.cucumber).
Modello: stan/18_logistica_mista.stan, lo stesso del capitolo (effetto casuale della capsula).
Uso, dalla cartella del progetto:  python python/cap18.py
"""
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
LIVELLI = ["O73.bean", "O75.bean", "O73.cucumber", "O75.cucumber"]

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap18_crowder.csv")
trt = dat["trt_num"].to_numpy()
n = dat["n"].to_numpy()
y = dat["germ"].to_numpy()
print(dat.groupby("trt")[["germ", "n"]].sum().assign(prop=lambda d: (d.germ / d.n).round(3)))

# --- Riferimento frequentista: glmer(cbind(germ, n - germ) ~ 0 + trt + (1 | plate), binomial) ---
# statsmodels non ha un glmer per massima verosimiglianza. Con una capsula per riga l'integrale
# sull'effetto casuale è a una dimensione: lo si calcola con la quadratura di Gauss-Hermite
# (30 nodi; glmer usa l'approssimazione di Laplace, i numeri possono differire di poco).
nodi, pesi = np.polynomial.hermite_e.hermegauss(30)
pesi = pesi / pesi.sum()


def menolog(par):
    alpha, s = par[:4], np.exp(par[4])
    eta = alpha[trt - 1][:, None] + s * nodi[None, :]
    ll = stats.binom.logpmf(y[:, None], n[:, None], special.expit(eta))
    return -np.sum(special.logsumexp(ll, b=pesi[None, :], axis=1))


ott = optimize.minimize(menolog, x0=np.r_[np.zeros(4), np.log(0.3)], method="BFGS")
print("Effetti fissi (logit):", dict(zip(LIVELLI, np.round(ott.x[:4], 4).tolist())))
print(f"sd tra capsule (quadratura): {np.exp(ott.x[4]):.4f}")
print("Riferimento R (lme4::glmer, Laplace, dal capitolo): fixef -0.4511 -0.5485 0.0757 0.7883;"
      " sd plate 0.23459")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("18_logistica_mista")
fit = campiona(mod, {"N": len(y), "K": 4, "trt": trt, "n": n, "y": y})
diagnostica(fit)
print(riassunto(fit, ["alpha", "sigma_u", "p_tipica", "p_media"]))
print("Livelli:", LIVELLI)

# --- Grafico: probabilità media con intervallo al 95% e proporzioni delle capsule ----------------
pm = fit.stan_variable("p_media")
ordine = [3, 1, 2, 0]          # dall'alto: O73 bean, O73 cucumber, O75 bean, O75 cucumber
fig, ax = nuova_figura(16, 8)
for riga, k in enumerate(ordine):
    q = np.quantile(pm[:, k], [0.025, 0.5, 0.975])
    ax.plot([q[0], q[2]], [riga, riga], color=COL_DATI, lw=2, solid_capstyle="butt")
    ax.plot(q[1], riga, "o", color=COL_DATI, ms=5)
    prop = y[trt == k + 1] / n[trt == k + 1]
    ax.plot(prop, np.full(prop.size, riga + 0.25), "|", color=COL_ACCENTO, ms=9, mew=1.3)
ax.set_yticks(range(4), [LIVELLI[k].replace(".", " : ") for k in ordine])
ax.text(0.0, 3.55, "trattini: capsule osservate", color=COL_ACCENTO, fontsize=8.5)
ax.text(0.0, -0.45, "punto e barra: germinazione media (intervallo 95%)", color=COL_DATI,
        fontsize=8.5)
ax.set_ylim(-0.6, 3.75)
ax.set_xlabel("probabilità di germinazione")
ax.set_title("Con l'effetto della capsula gli intervalli coprono la variabilità")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.spines["bottom"].set_bounds(0, 0.85)
salva_figura(fig, "cap18")
