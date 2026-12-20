"""Capitolo 9 - Modello misto: blocchi come effetto casuale (versione CmdStanPy).

Dati: agridat::omer.sorghum, 18 genotipi di sorgo in 4 blocchi, ambiente E6 (Sudan), resa in t/ha;
esportati da R in dati/python/cap09_omer_sorghum_E6.csv (R/esporta_csv/cap09.R) con gli indici
g (genotipo) e blk (blocco) nell'ordine dei livelli di R.
Modelli: stan/09_intercetta_casuale_centrata.stan e stan/09_intercetta_casuale.stan (non centrata),
gli stessi del capitolo.
Uso, dalla cartella del progetto:  python python/cap09.py
"""
import logging
import warnings

import cmdstanpy
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)
for _h in cmdstanpy.utils.get_logger().handlers:   # solo avvisi, niente messaggi INFO
    _h.setLevel(logging.WARNING)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap09_omer_sorghum_E6.csv")
print("Medie dei blocchi (t/ha):")
print(dat.groupby("rep")["y"].mean().round(6))

# --- Riferimento frequentista (lmer(y ~ 0 + gen + (1 | rep)) in R) --------------------------------
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    mf = smf.mixedlm("y ~ 0 + C(gen)", data=dat, groups=dat["rep"]).fit(reml=True)
print(f"REML: sd blocchi {np.sqrt(mf.cov_re.iloc[0, 0]):.6f}, sd residua {np.sqrt(mf.scale):.6f}")

# --- Stima e confronto delle due parametrizzazioni -----------------------------------------------
lista = {"N": len(dat), "J": dat["g"].max(), "B": dat["blk"].max(),
         "g": dat["g"].to_numpy(), "blk": dat["blk"].to_numpy(), "y": dat["y"].to_numpy()}
fit_c = campiona(modello("09_intercetta_casuale_centrata"), lista)
fit_nc = campiona(modello("09_intercetta_casuale"), lista)
for nome, fit in (("centrata", fit_c), ("non centrata", fit_nc)):
    div = fit.method_variables()["divergent__"].sum(axis=0).astype(int)
    print(f"Versione {nome}: divergenze per catena {div.tolist()}")
diagnostica(fit_nc)
print(riassunto(fit_nc, ["sigma_b", "sigma", "icc"]))

# L'imbuto della versione centrata: le divergenze stanno dove sigma_b è piccola
sb = fit_c.stan_variable("sigma_b")
div_c = fit_c.method_variables()["divergent__"].ravel(order="F").astype(bool)
print(f"Centrata: mediana di sigma_b nelle iterazioni divergenti {np.median(sb[div_c]):.4f} "
      f"contro {np.median(sb):.4f} in tutte")

# --- Grafico: medie dei 18 genotipi --------------------------------------------------------------
mu = fit_nc.stan_variable("mu")
geni = dat.drop_duplicates("g").sort_values("g")["gen"].to_numpy()
ordine = np.argsort(np.median(mu, axis=0))
oss = dat.groupby("g")["y"].mean().to_numpy()
fig, ax = nuova_figura(16, 12)
for riga, k in enumerate(ordine):
    q = np.quantile(mu[:, k], [0.05, 0.25, 0.5, 0.75, 0.95])
    ax.plot([q[0], q[4]], [riga, riga], color=COL_DATI, lw=0.7)
    ax.plot([q[1], q[3]], [riga, riga], color=COL_DATI, lw=2.2)
    ax.plot(q[2], riga, "o", color=COL_DATI, ms=3.5)
    ax.plot(oss[k], riga, "|", color=COL_ACCENTO, ms=6)
ax.text(oss[ordine[-1]], len(ordine) - 0.3, "media osservata", fontsize=8, color=COL_ACCENTO,
        ha="center", va="bottom")
ax.set_yticks(range(len(ordine)), geni[ordine])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("resa media del genotipo (t/ha); tratto spesso 50%, sottile 90%")
ax.set_ylim(-0.7, len(ordine) + 0.3)
fig.suptitle("Sorgo, ambiente E6: G15 e G14 si staccano dagli altri 16 genotipi",
             x=0.01, ha="left", fontsize=10.5)
ax.spines["bottom"].set_position(("outward", 4))
salva_figura(fig, "cap09")
