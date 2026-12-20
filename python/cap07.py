"""Capitolo 7 - Blocchi randomizzati: il modello generico Y, X, K (versione CmdStanPy).

Dati: statforbiology::getAgroData("WinterWheat2002"), frumento duro, 8 genotipi in 3 blocchi, e
getAgroData("WinterWheat"), la prova poliennale. La matrice del disegno X (model.matrix di lm) e la
matrice dei contrasti K (emmeans@linfct) sono costruite in R ed esportate in dati/python/cap07_*.csv
(R/esporta_csv/cap07.R): ricostruirle in Python con le stesse codifiche sarebbe fragile.
Modello: stan/07_anova_generica.stan, lo stesso del capitolo (un solo file per ogni disegno).
Uso, dalla cartella del progetto:  python python/cap07.py
"""
import logging

import cmdstanpy
import numpy as np
import pandas as pd

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)
for _h in cmdstanpy.utils.get_logger().handlers:   # solo avvisi, niente messaggi INFO
    _h.setLevel(logging.WARNING)


def emmeans_da_XK(y, X, K):
    """Medie marginali di emmeans: K * beta dei minimi quadrati, con errore standard."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    s2 = res @ res / (len(y) - np.linalg.matrix_rank(X))
    cov = s2 * np.linalg.pinv(X.T @ X)
    return K @ beta, np.sqrt(np.diag(K @ cov @ K.T))


# --- Dati: frumento duro, blocchi randomizzati ---------------------------------------------------
dx = leggi_csv("cap07_ww2002_X.csv")
dk = leggi_csv("cap07_ww2002_K.csv")
print(dx[["Plot", "Block", "Genotype", "Yield"]].head(6))
X = dx.iloc[:, 4:].to_numpy(float)
K = dk.iloc[:, 1:].to_numpy(float)
Y = dx["Yield"].to_numpy()

# --- Riferimento frequentista (lm + emmeans in R) ------------------------------------------------
em, se = emmeans_da_XK(Y, X, K)
print(pd.DataFrame({"Genotipo": dk["etichetta"], "emmean": em.round(3), "SE": se.round(3)}))

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("07_anova_generica")
fit = campiona(mod, {"N": X.shape[0], "P": X.shape[1], "M": K.shape[0], "Y": Y, "X": X, "K": K})
diagnostica(fit)
print(riassunto(fit, ["sigma", "mu"]))

# Confronto con emmeans
mu = fit.stan_variable("mu")
print(pd.DataFrame({"Genotipo": dk["etichetta"], "emmeans": em, "Stan": mu.mean(axis=0)}).round(4))

# --- Prove poliennali: lo stesso file Stan, cambiano solo X e K ----------------------------------
dx2 = leggi_csv("cap07_ww_X.csv")
dk2 = leggi_csv("cap07_ww_K.csv")
X2 = dx2.iloc[:, 1:].to_numpy(float)      # colonne ridondanti già tolte in R (coefficiente NA)
K2 = dk2.iloc[:, 1:].to_numpy(float)
Y2 = dx2["Yield"].to_numpy()
fit2 = campiona(mod, {"N": X2.shape[0], "P": X2.shape[1], "M": K2.shape[0], "Y": Y2, "X": X2, "K": K2})
diagnostica(fit2)
en = fit2.method_variables()["energy__"]           # (iterazioni, catene)
ebfmi = np.sum(np.diff(en, axis=0) ** 2, axis=0) / np.sum((en - en.mean(axis=0)) ** 2, axis=0)
print("E-BFMI per catena:", np.round(ebfmi, 3))
tab2 = riassunto(fit2, "mu").head(6)
em2, _ = emmeans_da_XK(Y2, X2, K2)
tab2.insert(0, "etichetta", dk2["etichetta"].head(6).to_numpy())
tab2.insert(1, "emmeans", em2[:6].round(3))
print(tab2)
print(f"Massima differenza |Stan - emmeans| sulle {len(em2)} medie: "
      f"{np.max(np.abs(fit2.stan_variable('mu').mean(axis=0) - em2)):.3f}")

# --- Grafico: medie marginali dei genotipi con emmeans sovrapposti -------------------------------
ordine = np.argsort(np.median(mu, axis=0))
fig, ax = nuova_figura()
for riga, k in enumerate(ordine):
    q = np.quantile(mu[:, k], [0.025, 0.25, 0.5, 0.75, 0.975])
    col = COL_ACCENTO if k == ordine[0] else COL_DATI
    ax.plot([q[0], q[4]], [riga, riga], color=col, lw=0.8)
    ax.plot([q[1], q[3]], [riga, riga], color=col, lw=2.4)
    ax.plot(q[2], riga, "o", color=col, ms=4)
    ax.plot(em[k], riga + 0.28, "|", color="#888888", ms=6)
ax.text(em[ordine[-1]], len(ordine) - 1 + 0.45, "emmeans", fontsize=8, color="#888888", ha="center")
ax.set_yticks(range(len(ordine)), dk["etichetta"].to_numpy()[ordine])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("resa media marginale (t/ha); tratto spesso 50%, sottile 95%")
fig.suptitle("Frumento duro 2002: Stan ritrova le medie di emmeans; SIMETO è l'ultimo",
             x=0.01, ha="left", fontsize=10.5)
ax.spines["bottom"].set_position(("outward", 4))
salva_figura(fig, "cap07")
