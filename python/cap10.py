"""Capitolo 10 - Split-plot (versione CmdStanPy).

Dati: nlme::Oats, l'esperimento di Yates (1935): 3 varietà di avena sulle parcelle principali,
4 dosi di azoto sulle sub-parcelle, 6 blocchi; resa convertita in t/ha. Esportati da R in
dati/python/cap10_oats.csv (R/esporta_csv/cap10.R) con gli indici a (varietà), v (azoto),
blk (blocco) e pp (parcella principale).
Modello: stan/10_split_plot.stan, lo stesso del capitolo, adapt_delta = 0.99.
Uso, dalla cartella del progetto:  python python/cap10.py
"""
import logging
import warnings

import cmdstanpy
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)
for _h in cmdstanpy.utils.get_logger().handlers:   # solo avvisi, niente messaggi INFO
    _h.setLevel(logging.WARNING)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap10_oats.csv")
varieta = dat.drop_duplicates("a").sort_values("a")["Variety"].to_numpy()
dosi = np.sort(dat["nitro"].unique())
print(dat.groupby(["Variety", "nitro"])["y"].mean().unstack().round(3))

# --- Riferimento frequentista --------------------------------------------------------------------
# In R: lmer(y ~ Variety * nitro + (1 | Block/Variety)). Disegno bilanciato: i test F di anova(lmer)
# coincidono con quelli dell'ANOVA classica a due strati d'errore (varietà contro Block:Variety).
aov = sm.stats.anova_lm(smf.ols("y ~ C(Block) + C(Variety) * C(nitro) + C(Block):C(Variety)",
                                data=dat).fit())
ms_w = aov.loc["C(Block):C(Variety)", "mean_sq"]
ms_e = aov.loc["Residual", "mean_sq"]
for termine, err in (("C(Variety)", ms_w), ("C(nitro)", ms_e), ("C(Variety):C(nitro)", ms_e)):
    print(f"{termine:22s} SS {aov.loc[termine, 'sum_sq']:.4f}  F {aov.loc[termine, 'mean_sq'] / err:.4f}")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    mm = smf.mixedlm("y ~ C(Variety) * C(nitro)", data=dat, groups=dat["Block"], re_formula="1",
                     vc_formula={"pp": "0 + C(Variety)"}).fit(reml=True)
print(f"REML: sd blocchi {np.sqrt(mm.cov_re.iloc[0, 0]):.5f}, "
      f"sd parcelle principali {np.sqrt(mm.vcomp[0]):.5f}, sd residua {np.sqrt(mm.scale):.5f}")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("10_split_plot")
fit = campiona(mod, {"N": len(dat), "A": 3, "V": 4, "R": 6, "W": 18,
                     "a": dat["a"].to_numpy(), "v": dat["v"].to_numpy(),
                     "blk": dat["blk"].to_numpy(), "pp": dat["pp"].to_numpy(),
                     "y": dat["y"].to_numpy()},
               adapt_delta=0.99)
diagnostica(fit)
print(riassunto(fit, ["media_A", "media_V", "sigma_b", "sigma_w", "sigma"]))

# --- Grafico: risposta all'azoto per varietà -----------------------------------------------------
mu = fit.stan_variable("mu")                     # (iterazioni, A, V)
colori = ["#0072B2", "#D55E00", "#009E73"]
fig, ax = nuova_figura()
fine = np.median(mu[:, :, -1], axis=0)
pos = fine.copy()                                # etichette distanziate di almeno 0,09 t/ha
for k in np.argsort(fine)[1:]:
    pos[k] = max(pos[k], pos[np.argsort(fine)][np.argsort(fine).tolist().index(k) - 1] + 0.09)
estremi = []
for i in range(3):
    q = np.quantile(mu[:, i, :], [0.05, 0.5, 0.95], axis=0)
    x = dosi + (i - 1) * 0.012
    ax.vlines(x, q[0], q[2], color=colori[i], lw=0.8)
    ax.plot(x, q[1], "o-", color=colori[i], ms=4, lw=1)
    ax.text(dosi[-1] + 0.03, pos[i], varieta[i], color=colori[i], fontsize=8.5, va="center")
    estremi += [q[0].min(), q[2].max()]
ax.set_xticks(dosi)
ax.set_xlim(-0.05, 0.75)
ax.set_xlabel("azoto (cwt/acro, le dosi di Yates 1935)")
ax.set_ylabel("resa (t/ha)")
ax.set_title("Avena: la resa cresce con l'azoto allo stesso modo nelle tre varietà")
ax.text(0, ax.get_ylim()[1], "mediana e intervallo al 90% delle medie di cella", fontsize=8,
        color="#666666", va="top")
assi_range(ax, dosi, estremi)
salva_figura(fig, "cap10")
