"""Capitolo 46 - Più sensori, una misura: errore di misura (versione CmdStanPy).

Dati simulati: dati/46_sensori.csv (100 celle, 3 sensori di NNI; il sensore 3 manca in 30 celle),
lo stesso file del capitolo.
Modello: stan/46_fusione_sensori.stan, lo stesso del capitolo (NNI latente; sensore 1 di
riferimento con prior informativa sul suo errore).
Uso, dalla cartella del progetto:  python python/cap46.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
letture = leggi_csv("46_sensori.csv")
print(letture["sensore"].value_counts().sort_index().to_string())
print(letture.groupby("sensore")["nni_letto"].mean().round(3).to_string())
celle = letture[["cella", "x_m", "y_m"]].drop_duplicates().sort_values("cella")
celle = celle.reset_index(drop=True)

# --- Riferimento frequentista: calibrare il sensore 2 sul sensore 1 con una regressione ----------
larghe = letture.pivot(index="cella", columns="sensore", values="nni_letto")
larghe.columns = [f"s{c}" for c in larghe.columns]
print("lm(sensore 2 ~ sensore 1):", smf.ols("s2 ~ s1", data=larghe).fit().params.round(4).to_dict())

# --- Stima con Stan ------------------------------------------------------------------------------
dati_stan = {"C": 100, "S": 3, "M": len(letture), "cella": letture["cella"].to_numpy(),
             "sensore": letture["sensore"].to_numpy(), "lettura": letture["nni_letto"].to_numpy(),
             "sigma_rif": 0.035}
fit = campiona(modello("46_fusione_sensori"), dati_stan)
diagnostica(fit)
energia = fit.method_variables()["energy__"]               # (draws, catene)
ebfmi = np.sum(np.diff(energia, axis=0) ** 2, axis=0) / np.sum((energia - energia.mean(axis=0)) ** 2,
                                                             axis=0)
print("E-BFMI per catena:", np.round(ebfmi, 3))
print(riassunto(fit, ["mu", "tau", "d", "k", "sigma"]))
tutto = fit.summary().drop(index="lp__")
print(f"R-hat massimo {tutto['R_hat'].max():.3f}; ESS minimo {tutto['ESS_bulk'].min():.0f} (bulk), "
      f"{tutto['ESS_tail'].min():.0f} (coda), compresi i 100 NNI")

# --- Quanto pesa ogni sensore --------------------------------------------------------------------
tau = fit.stan_variable("tau")
sig = fit.stan_variable("sigma")
print("quota della varianza letta che è segnale vero:",
      np.round((tau[:, None] ** 2 / (tau[:, None] ** 2 + sig ** 2)).mean(axis=0), 2))

# --- Non mediare le letture ----------------------------------------------------------------------
nni = fit.stan_variable("nni")                            # (draws, 100)
celle["stima"] = nni.mean(axis=0)
celle["sd"] = nni.std(axis=0, ddof=1)
celle["media_semplice"] = letture.groupby("cella")["nni_letto"].mean().to_numpy()
celle["n_letture"] = letture.groupby("cella").size().to_numpy()
celle["p_sotto"] = np.mean(nni < 0.80, axis=0)            # P(NNI < 0,80)
print("media semplice - stima, per numero di letture:")
print((celle["media_semplice"] - celle["stima"]).groupby(celle["n_letture"]).mean().round(3)
      .to_string())
print(f"sd tra celle {tau.mean():.3f}; sd a posteriori di una cella {celle['sd'].mean():.3f}")
classe = pd.cut(celle["p_sotto"], [-0.01, 0.1, 0.9, 1],
                labels=["sicura sopra", "incerta", "sicura sotto"])
print(classe.value_counts().sort_index().to_string())
cambia = (celle["media_semplice"] < 0.80) != (celle["stima"] < 0.80)
print(f"celle che cambiano classe: {cambia.sum()}")

# --- Grafico: stima del modello contro media semplice --------------------------------------------
fig, axs = nuova_figura(18, 9.5, ncols=2, sharey=True)
lim = [celle[["media_semplice", "stima"]].min().min() - 0.03,
       celle[["media_semplice", "stima"]].max().max() + 0.03]
for ax, n in zip(axs, (3, 2)):
    sel = celle["n_letture"] == n
    q = np.quantile(nni[:, sel.to_numpy()], [0.025, 0.25, 0.75, 0.975], axis=0)
    xm = celle.loc[sel, "media_semplice"].to_numpy()
    col = np.where(cambia[sel], COL_ACCENTO, COL_DATI)
    ax.plot(lim, lim, color="#bbbbbb", lw=0.6)
    ax.axhline(0.80, color="#999999", lw=0.5, ls="--")
    ax.axvline(0.80, color="#999999", lw=0.5, ls="--")
    for i in range(len(xm)):
        ax.plot([xm[i]] * 2, q[[0, 3], i], color=col[i], lw=0.4, alpha=0.6)
        ax.plot([xm[i]] * 2, q[[1, 2], i], color=col[i], lw=1.2, alpha=0.8)
    ax.scatter(xm, celle.loc[sel, "stima"], s=8, color=col, zorder=3)
    ax.set_title(f"{n} letture ({sel.sum()} celle)")
    ax.set_xlabel("media semplice delle letture (NNI)")
    assi_range(ax, lim, lim)
axs[0].set_ylabel("NNI stimato dal modello")
axs[0].text(lim[0] + 0.01, lim[1] - 0.01, "diagonale: stima = media", color="#999999",
            fontsize=8, va="top")
axs[1].text(lim[1], lim[0] + 0.01, f"in rosso: {cambia.sum()} celle che passano\n"
            "dall'altra parte della soglia 0,80", color=COL_ACCENTO, fontsize=8, ha="right")
fig.suptitle("Il modello toglie lo scostamento del sensore 3 e riporta le letture estreme verso "
             "la media", x=0.01, ha="left", fontsize=11)
salva_figura(fig, "cap46")
