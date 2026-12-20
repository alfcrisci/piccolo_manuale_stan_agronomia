"""Capitolo 11 - Pendenze casuali: la risposta all'azoto varia tra luoghi e anni (versione CmdStanPy).

Dati: agridat::engelstad.nitro, mais in Tennessee, 2 località x 5 anni (1962-1966); si usa la parte
lineare della risposta (0, 67, 134 kg/ha di azoto), x in centinaia di kg/ha. Esportati da R in
dati/python/cap11_engelstad.csv (R/esporta_csv/cap11.R) con l'indice campo_id (ordine dei livelli R).
Modello: stan/11_pendenze_casuali.stan, lo stesso del capitolo, adapt_delta = 0.95.
Uso, dalla cartella del progetto:  python python/cap11.py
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
dat = leggi_csv("cap11_engelstad.csv")
campi = dat.drop_duplicates("campo_id").sort_values("campo_id")["campo"].to_numpy()
print(f"{len(dat)} osservazioni, {len(campi)} campi; dosi {sorted(dat['nitro'].unique().tolist())} kg/ha")

# --- Riferimento frequentista (lmer(yield ~ x + (x | campo)) in R) --------------------------------
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    mf = smf.mixedlm("Q('yield') ~ x", data=dat, groups=dat["campo"], re_formula="~x").fit(reml=True)
cov = mf.cov_re.to_numpy()
print("Effetti fissi:", mf.fe_params.round(5).to_dict())
print(f"REML: sd intercette {np.sqrt(cov[0, 0]):.4f}, sd pendenze {np.sqrt(cov[1, 1]):.4f}, "
      f"correlazione {cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]):.3f}, sd residua {np.sqrt(mf.scale):.4f}")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("11_pendenze_casuali")
fit = campiona(mod, {"N": len(dat), "F": len(campi), "campo": dat["campo_id"].to_numpy(),
                     "x": dat["x"].to_numpy(), "y": dat["yield"].to_numpy()},
               adapt_delta=0.95)
diagnostica(fit)
print(riassunto(fit, ["a", "b", "tau", "rho", "sigma"]))
pend = fit.stan_variable("pendenza_campo")
print(pd.DataFrame({"campo": campi, "pendenza": pend.mean(axis=0)}).round(4))
rho = fit.stan_variable("rho")
print(f"P(rho < 0) = {np.mean(rho < 0):.3f}")

# --- Grafico: pendenze per campo, stima separata contro stima gerarchica (shrinkage) -------------
sep = np.array([np.polyfit(dat.loc[dat["campo_id"] == k + 1, "x"],
                           dat.loc[dat["campo_id"] == k + 1, "yield"], 1)[0] for k in range(len(campi))])
med = np.median(pend, axis=0)
q = np.quantile(pend, [0.05, 0.95], axis=0)
ordine = np.argsort(med)
b = np.median(fit.stan_variable("b"))
fig, ax = nuova_figura(16, 11)
ax.axvline(b, color="#bbbbbb", lw=0.6)
ax.text(b, len(campi) - 0.3, f"pendenza media {b:.1f}".replace(".", ","), color="#888888",
        fontsize=8, ha="center", va="bottom")
for riga, k in enumerate(ordine):
    ax.plot(q[:, k], [riga, riga], color=COL_ACCENTO, lw=0.8)
    ax.annotate("", (med[k], riga), (sep[k], riga),
                arrowprops=dict(arrowstyle="->", color="#999999", lw=0.6))
    ax.plot(sep[k], riga, "o", mfc="none", mec=COL_DATI, ms=4)
    ax.plot(med[k], riga, "o", color=COL_ACCENTO, ms=4)
k0 = ordine[0]
ax.text(sep[k0], -0.6, "stima separata", fontsize=8, color=COL_DATI, ha="center", va="top")
ax.text(med[k0] + 1, -0.6, "gerarchica (IC 90%)", fontsize=8, color=COL_ACCENTO, ha="left", va="top")
ax.set_yticks(range(len(campi)), campi[ordine])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_ylim(-1.2, len(campi) + 0.2)
ax.set_xlabel("risposta all'azoto (q/ha ogni 100 kg/ha di N)")
fig.suptitle("Engelstad: le pendenze dei singoli campi si avvicinano alla media",
             x=0.01, ha="left", fontsize=10.5)
ax.spines["bottom"].set_position(("outward", 4))
salva_figura(fig, "cap11")
