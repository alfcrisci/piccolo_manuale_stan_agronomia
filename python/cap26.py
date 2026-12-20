"""Capitolo 26 - Stabilità genotipo x ambiente: Finlay-Wilkinson e varianza di stabilità
(versione CmdStanPy).

Dati: agricolae::plrv, 28 cloni di patata in 6 ambienti del Perù, 3 repliche; medie clone x
località esportate da R (R/esporta_csv/cap26.R) in dati/python/cap26_plrv_medie.csv, con gli
indici 1..K dei fattori come in R (livelli in ordine alfabetico).
Modello: stan/26_stabilita.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap26.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

# --- Dati ----------------------------------------------------------------------------------------
medie = leggi_csv("cap26_plrv_medie.csv", dtype={"Genotype": str})
cloni = medie.drop_duplicates("gen").sort_values("gen")["Genotype"].to_list()
print("Resa media per località (t/ha):")
print(medie.groupby("Locality")["y"].mean().round(5))

# --- Riferimento frequentista (come lm(y ~ 0 + Genotype + Genotype:h) in R) ----------------------
# h = media della località meno media generale, calcolato prima e trattato come noto
fw = smf.ols("y ~ 0 + C(Genotype) + C(Genotype):h", data=medie).fit()
pend_classiche = pd.Series({g: fw.params[f"C(Genotype)[{g}]:h"] for g in cloni})

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("26_stabilita")
dati = {"N": len(medie), "G": len(cloni), "E": int(medie["amb"].max()),
        "gen": medie["gen"].to_numpy(), "amb": medie["amb"].to_numpy(), "y": medie["y"].to_numpy()}
fit = campiona(mod, dati, adapt_delta=0.95)
diagnostica(fit)
print(riassunto(fit, ["tau_b", "mu_s", "tau_s"]))
rhat = fit.summary()["R_hat"]
print(f"R-hat massimo: {rhat.max():.3f}")

ris = pd.DataFrame({"clone": cloni,
                    "media": fit.stan_variable("a").mean(axis=0),
                    "pendenza": fit.stan_variable("pendenza").mean(axis=0),
                    "P_pend_sopra_1": fit.stan_variable("piu_reattivo").mean(axis=0),
                    "s_stabilita": fit.stan_variable("s").mean(axis=0),
                    "pend_classica": pend_classiche.to_numpy()})
pd.set_option("display.width", 120)
print(ris.sort_values("media", ascending=False).round(4).to_string(index=False))
dist_b = np.abs(ris["pendenza"] - 1).mean()
dist_c = np.abs(ris["pend_classica"] - 1).mean()
print(f"Distanza media da 1: pendenze bayesiane {dist_b:.3f}, classiche {dist_c:.3f} "
      "(le bayesiane sono attirate verso 1 da tau_b)")

# --- Grafico: resa media contro pendenza, dimensione = deviazione di stabilità -------------------
fig, ax = nuova_figura()
dim = 25 * ris["s_stabilita"] / ris["s_stabilita"].mean()
ax.scatter(ris["media"], ris["pendenza"], s=dim, color=COL_DATI, alpha=0.75, lw=0)
ax.axhline(1, color="#999999", lw=0.6, ls="--")
ax.text(ris["media"].min(), 1.01, "pendenza media = 1", color="#888888", fontsize=8, va="bottom")
da_etichettare = ris.nlargest(3, "media").index.union(ris.nsmallest(1, "media").index)
da_etichettare = da_etichettare.union(ris.nsmallest(1, "s_stabilita").index)
for i in da_etichettare:
    ax.annotate(ris.loc[i, "clone"], (ris.loc[i, "media"], ris.loc[i, "pendenza"]),
                xytext=(4, 3), textcoords="offset points", fontsize=8, color=COL_ACCENTO)
ax.text(ris["media"].max(), ris["pendenza"].min(),
        "area dei punti: deviazione di stabilità s\n(grande = forte interazione residua)",
        ha="right", va="bottom", fontsize=8, color="#888888")
ax.set_xlabel("resa media del clone nell'ambiente medio (t/ha)")
ax.set_ylabel("pendenza di Finlay-Wilkinson")
ax.set_title("I cloni più produttivi sono anche i più reattivi agli ambienti buoni")
assi_range(ax, ris["media"], ris["pendenza"])
salva_figura(fig, "cap26")
