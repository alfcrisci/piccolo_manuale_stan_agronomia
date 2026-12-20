"""Capitolo 39 - Priors da un esperimento precedente (versione CmdStanPy).

Dati: agridat::lasrosas.corn, anni 1999 e 2001, esportati da R in dati/python/cap39_lasrosas.csv
(R/esporta_csv/cap39.R). Il piccolo campione del 2001 prende una riga ogni 25 (69 punti; il testo del capitolo dice 68).
Modello: stan/39_priori_informative.stan, lo stesso del capitolo (priors passate come dati).
Uso, dalla cartella del progetto:  python python/cap39.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
lr = leggi_csv("cap39_lasrosas.csv")
d99 = lr[lr["year"] == 1999].reset_index(drop=True)
d01 = lr[lr["year"] == 2001].reset_index(drop=True)
d01s = d01.iloc[::25].reset_index(drop=True)          # come seq(1, nrow(d01), by = 25) in R
print(f"1999: {len(d99)} punti; 2001: {len(d01)} punti; piccolo campione 2001: {len(d01s)}")
print("(seq(1, 1705, by = 25) in R dà 69 righe, come qui; il testo del capitolo dice 68)")

# --- Riferimento frequentista (il capitolo non ne ha uno: lm sul piccolo campione del 2001) ------
for nome, d in (("2001, piccolo campione", d01s), ("2001, tutti i dati", d01)):
    m = smf.ols("Q('yield') ~ nitro", data=d).fit()
    ic = m.conf_int().loc["nitro"]
    print(f"lm {nome}: pendenza {m.params['nitro']:.4f}  IC 95% [{ic[0]:.4f}, {ic[1]:.4f}]")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("39_priori_informative")
vaghe = {"a_media": 70, "a_sd": 30, "b_media": 0, "b_sd": 0.5}


def dati(d, priori):
    return {"N": len(d), "x": d["nitro"].to_numpy(), "y": d["yield"].to_numpy(), **priori}


# Passo 1: il 1999 con priors vaghe
f99 = campiona(mod, dati(d99, vaghe))
diagnostica(f99)
print("1999, priors vaghe:")
print(riassunto(f99, ["a_c", "b", "sigma"]))
a99, b99 = f99.stan_variable("a_c"), f99.stan_variable("b")

# Passo 2: il 2001 con priors vaghe e con priors dal 1999 (deviazione standard raddoppiata)
info = {"a_media": a99.mean(), "a_sd": 2 * a99.std(ddof=1),
        "b_media": b99.mean(), "b_sd": 2 * b99.std(ddof=1)}
print("Priori informativa dal 1999:", {k: round(float(v), 4) for k, v in info.items()})
f01_vaga = campiona(mod, dati(d01s, vaghe))
f01_info = campiona(mod, dati(d01s, info))
for nome, f in (("2001, 69 punti, priors vaghe", f01_vaga),
                ("2001, 69 punti, priori dal 1999", f01_info)):
    print(nome + ":")
    diagnostica(f)
    print(riassunto(f, ["b", "guadagno_100", "p_conviene"]))

# Il controllo: tutti i dati del 2001
f01_tutti = campiona(mod, dati(d01, vaghe))
diagnostica(f01_tutti)
print("2001, tutti i dati, priors vaghe:")
print(riassunto(f01_tutti, ["b", "guadagno_100"]))

# --- Grafico: posteriori della pendenza ----------------------------------------------------------
fig, ax = nuova_figura(16, 9)
griglia = np.linspace(-0.10, 0.15, 600)
curve = [(b99, "1999, tutti i dati", "#009E73"),
         (f01_vaga.stan_variable("b"), "2001, 69 punti, priors vaghe", "#D55E00"),
         (f01_info.stan_variable("b"), "2001, 69 punti, priori dal 1999", "#0072B2")]
for b, etichetta, col in curve:
    dens = stats.gaussian_kde(b)(griglia)
    ax.fill_between(griglia, dens, color=col, alpha=0.18, lw=0)
    ax.plot(griglia, dens, color=col, lw=1.2)
    i = np.argmax(dens)
    if "vaghe" in etichetta:
        ax.text(-0.095, dens.max() * 2.2, etichetta, color=col, fontsize=8.5, va="bottom")
    elif "1999, tutti" in etichetta:
        ax.text(griglia[i] + 0.004, dens[i] * 0.95, etichetta, color=col, fontsize=8.5)
    else:
        ax.text(griglia[i] + 0.012, dens[i] * 0.55, etichetta, color=col, fontsize=8.5)
b_tutti = np.median(f01_tutti.stan_variable("b"))
ax.axvline(b_tutti, color=COL_DATI, lw=1, ls="--")
ax.text(b_tutti - 0.003, ax.get_ylim()[1] * 0.8, "2001,\ntutti i dati", color=COL_DATI,
        fontsize=8.5, ha="right", va="top")
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("pendenza (q/ha per kg N)")
ax.set_title("La priori del 1999 stringe l'intervallo, ma lo tiene lontano dal 2001 vero")
assi_range(ax, griglia, [0, 1])
salva_figura(fig, "cap39")
