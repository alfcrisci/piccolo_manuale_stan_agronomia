"""Capitolo 28 - Risposta all'azoto e dose economicamente ottimale (versione CmdStanPy).

Dati: agridat::hernandez.nitrogen, mais in 5 siti del Minnesota nel 2006, dosi di azoto da 0 a
269 kg/ha, 4 repliche (Hernandez e Mulla, 2008); esportati da R (R/esporta_csv/cap28.R) in
dati/python/cap28_hernandez.csv con l'indice 1..S del sito.
Modello: stan/28_azoto_plateau.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap28.py
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from comune import (COL_DATI, assi_range, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap28_hernandez.csv")
siti = dat.drop_duplicates("sito").sort_values("sito")["site"].to_list()
print(dat.groupby(["site", "nitro"])["yield"].mean().unstack(0).round(2))

# --- Rapporto dei prezzi -------------------------------------------------------------------------
prezzo_N, prezzo_mais = 1.0, 0.20                  # euro/kg
r = (prezzo_N / prezzo_mais) * 100 / 1000          # Mg di granella per 100 kg di N
print(f"r = {r} Mg di granella per 100 kg di N")

# --- Riferimento frequentista: un sito (come nls in R) -------------------------------------------
def quad_plateau(x, a, b, c):
    x0 = -b / (2 * c)
    return np.where(x < x0, a + b * x + c * x**2, a - b**2 / (4 * c))


s1 = dat[dat["site"] == "S1"]
coef, _ = curve_fit(quad_plateau, s1["nitro"], s1["yield"], p0=[4, 0.06, -0.0002])
print("Sito S1, quadratico-plateau con minimi quadrati (a, b, c):", np.round(coef, 7))
print(f"  plateau da {-coef[1] / (2 * coef[2]):.1f} kg/ha")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("28_azoto_plateau")
fit = campiona(mod, {"N": len(dat), "S": len(siti), "sito": dat["sito"].to_numpy(),
                     "x": dat["nitro"].to_numpy() / 100, "y": dat["yield"].to_numpy(), "r": r},
               adapt_delta=0.99)
diagnostica(fit)
rh = fit.summary()["R_hat"]
print(f"R-hat massimo: lp__ {rh['lp__']:.3f}, parametri {rh.drop('lp__').max():.3f}")
pd.set_option("display.width", 160, "display.max_columns", 20)
print(riassunto(fit, ["plateau_kg", "EONR_kg", "EONR_nuovo_sito"]))
nuovo = fit.stan_variable("EONR_nuovo_sito")
print("EONR per un sito nuovo, intervallo 90%:", np.round(np.quantile(nuovo, [0.05, 0.95]), 1),
      "kg/ha (il più largo: include la variabilità tra siti)")

# --- Grafico: curve medie a posteriori per sito, con la EONR -------------------------------------
a, b, c = (fit.stan_variable(v) for v in ("a", "b", "c"))
x0 = fit.stan_variable("x0")
eonr = fit.stan_variable("EONR_kg").mean(axis=0)
griglia = np.linspace(0, dat["nitro"].max() / 100, 200)
toni = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7"]


def distanzia(y, gap):
    """Sposta in verticale le etichette perché distino almeno ``gap``."""
    ordine = np.argsort(y)
    out = np.array(y, dtype=float)
    for k in range(1, len(ordine)):
        i, j = ordine[k], ordine[k - 1]
        out[i] = max(out[i], out[j] + gap)
    return out


fig, ax = nuova_figura()
finali = []
for s, nome in enumerate(siti):
    d = dat[dat["sito"] == s + 1]
    ax.scatter(d["nitro"], d["yield"], s=8, color=toni[s], alpha=0.45, lw=0)
    xm = np.minimum(griglia[None, :], x0[:, s, None])
    curva = (a[:, s, None] + b[:, s, None] * xm + c[:, s, None] * xm**2).mean(axis=0)
    ax.plot(griglia * 100, curva, color=toni[s], lw=1.4)
    finali.append(curva[-1])
    ye = np.interp(eonr[s] / 100, griglia, curva)
    ax.plot([eonr[s]], [ye], marker="|", ms=8, color=toni[s], mew=1.4)
for s, yt in enumerate(distanzia(finali, 0.45)):
    ax.text(griglia[-1] * 100 + 4, yt, siti[s], color=toni[s], va="center", fontsize=8.5)
ax.text(265, dat["yield"].min(), "tacche: dose economicamente ottimale per sito\n"
        f"(azoto {prezzo_N:.2f} €/kg, mais {prezzo_mais:.2f} €/kg)",
        fontsize=8, color="#888888", va="bottom", ha="right")
ax.set_xlabel("azoto (kg/ha)")
ax.set_ylabel("resa di granella (Mg/ha)")
ax.set_title("La resa smette di salire tra 140 e 185 kg/ha di azoto,\nla dose ottimale cade poco prima",
             color=COL_DATI)
assi_range(ax, dat["nitro"], dat["yield"])
salva_figura(fig, "cap28")
