"""Capitolo 8 - Confronti multipli bayesiani (versione CmdStanPy).

Dati: statforbiology::getAgroData("WinterWheat2002"), frumento duro, 8 genotipi in 3 blocchi;
esportati da R in dati/python/cap08_ww2002.csv (R/esporta_csv/cap08.R) con gli indici g e blk
(ordine alfabetico dei livelli, come in R).
Modello: stan/08_confronti_multipli.stan (medie gerarchiche, blocchi sum_to_zero_vector),
adapt_delta = 0.95 come nel capitolo.
Uso, dalla cartella del progetto:  python python/cap08.py
"""
import logging
from itertools import combinations

import cmdstanpy
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)
for _h in cmdstanpy.utils.get_logger().handlers:   # solo avvisi, niente messaggi INFO
    _h.setLevel(logging.WARNING)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap08_ww2002.csv")
gen = sorted(dat["Genotype"].unique())
J, B = len(gen), dat["Block"].nunique()

# --- Riferimento frequentista: Tukey su lm(Yield ~ Genotype + Block) ------------------------------
ols = smf.ols("Yield ~ C(Genotype) + C(Block)", data=dat).fit()
medie = dat.groupby("Genotype")["Yield"].mean()    # disegno bilanciato: emmeans = medie
se = np.sqrt(2 * ols.scale / B)
righe = []
for a, b in combinations(gen, 2):
    d = medie[a] - medie[b]
    p = stats.studentized_range.sf(abs(d / se) * np.sqrt(2), J, ols.df_resid)
    righe.append({"contrasto": f"{a} - {b}", "stima": round(d, 4), "SE": round(se, 3),
                  "t": round(d / se, 3), "p Tukey": round(p, 4)})
print(pd.DataFrame(righe).to_string(index=False))
# Le lettere di multcomp::cld non hanno un equivalente diretto in statsmodels: dal capitolo
print("Riferimento R (multcomp::cld, dal capitolo): SIMETO a; DUILIO ab; tutti gli altri b")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("08_confronti_multipli")
fit = campiona(mod, {"N": len(dat), "J": J, "B": B, "g": dat["g"].to_numpy(),
                     "blk": dat["blk"].to_numpy(), "y": dat["Yield"].to_numpy()},
               adapt_delta=0.95)
diagnostica(fit)
print(riassunto(fit, ["mu0", "tau", "sigma"]))

# --- Probabilità per ogni coppia: riga i, colonna j = P(genotipo i > genotipo j) ------------------
mu = fit.stan_variable("mu")
P = pd.DataFrame(np.nan, index=gen, columns=gen)
for i in range(J):
    for j in range(J):
        if i != j:
            P.iloc[i, j] = np.mean(mu[:, i] > mu[:, j])
print(P.round(2))

# --- ROPE: differenze entro +/- 0,2 t/ha -----------------------------------------------------------
rope = 0.2
righe = []
for i, j in combinations(range(J), 2):
    d = mu[:, i] - mu[:, j]
    righe.append({"coppia": f"{gen[i]} - {gen[j]}", "P_maggiore": np.mean(d > rope),
                  "P_rope": np.mean(np.abs(d) <= rope), "P_minore": np.mean(d < -rope)})
print(pd.DataFrame(righe).round(5).to_string())

# --- Probabilità di essere il migliore e rango medio ---------------------------------------------
tab = pd.DataFrame({"genotipo": gen,
                    "P_migliore": fit.stan_variable("migliore").mean(axis=0),
                    "rango_medio": fit.stan_variable("rango").mean(axis=0)})
print(tab.sort_values("rango_medio").round(5).to_string(index=False))

# --- Grafico: matrice P(genotipo i > genotipo j), genotipi in ordine di rango ---------------------
ordine = tab.sort_values("rango_medio").index.to_numpy()
M = P.to_numpy()[np.ix_(ordine, ordine)]
nomi = [gen[k] for k in ordine]
fig, ax = nuova_figura(16, 12)
im = ax.imshow(np.where(np.isnan(M), 0.5, M), cmap="RdGy_r", vmin=0, vmax=1)
for i in range(J):
    for j in range(J):
        if i != j:
            v = M[i, j]
            ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=8,
                    color="white" if abs(v - 0.5) > 0.3 else COL_DATI,
                    fontweight="bold" if v > 0.95 or v < 0.05 else "normal")
ax.set_xticks(range(J), nomi, rotation=45, ha="right")
ax.set_yticks(range(J), nomi)
ax.tick_params(length=0)
for lato in ax.spines.values():
    lato.set_visible(False)
ax.set_xlabel("genotipo j")
ax.set_ylabel("genotipo i")
fig.suptitle("P(genotipo i > genotipo j): solo SIMETO è sicuramente inferiore a tutti\n"
             "(in grassetto le coppie con P > 0,95 o P < 0,05)", x=0.01, ha="left", fontsize=10.5)
salva_figura(fig, "cap08")
