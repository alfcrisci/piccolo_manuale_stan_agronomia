"""Capitolo 44 - Effetti causali: randomizzare o aggiustare (versione CmdStanPy).

Dati simulati: dati/44_causalita.csv (120 parcelle in 6 blocchi, FR e VR; le stesse parcelle con
trattamento randomizzato e scelto dall'agricoltore), lo stesso file del capitolo.
Modello: stan/44_causalita.stan, lo stesso del capitolo; le covariate entrano come matrice X
(anche con zero colonne).
Uso, dalla cartella del progetto:  python python/cap44.py
"""
import warnings

import arviz as az
import cmdstanpy
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, leggi_csv, modello,
                    nuova_figura, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
cmdstanpy.disable_logging()
warnings.filterwarnings("ignore", module="statsmodels")   # avvisi di convergenza di mixedlm

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("44_causalita.csv")
print(pd.crosstab(dat["schema"], dat["trattamento"]))
print(dat.groupby(["schema", "trattamento"])[["suolo_pre", "pendenza_pre", "ndvi_post",
                                              "resa_t_ha"]].mean().round(4))
SCHEMI = ["randomizzato", "osservazionale"]

# --- Riferimento frequentista (lmer con suolo e pendenza e intercetta casuale del blocco) --------
for sc in SCHEMI:
    d = dat[dat["schema"] == sc]
    m = smf.mixedlm("resa_t_ha ~ trattamento + suolo_pre + pendenza_pre", data=d,
                    groups=d["blocco"]).fit(reml=True)
    print(f"mixedlm {sc}: effetto VR = {m.fe_params['trattamento[T.VR]']:.4f}")

# --- Stima con Stan: tre insiemi di covariate per due disegni ------------------------------------
mod = modello("44_causalita")
covariate = {"naive": [], "pre": ["suolo_pre", "pendenza_pre"],
             "con_ndvi": ["suolo_pre", "pendenza_pre", "ndvi_post"]}
righe, fits, effetti = [], {}, {}
for sc in SCHEMI:
    d = dat[dat["schema"] == sc].reset_index(drop=True)
    for an, cov in covariate.items():
        X = d[cov].to_numpy(dtype=float).reshape(len(d), len(cov))
        X = X - X.mean(axis=0)                              # covariate centrate
        fit = campiona(mod, {"N": len(d), "B": 6, "blocco": d["blocco"].to_numpy(),
                             "vr": (d["trattamento"] == "VR").astype(float).to_numpy(),
                             "P": len(cov), "X": X, "resa": d["resa_t_ha"].to_numpy()},
                       adapt_delta=0.99, iter_sampling=2000)
        s = fit.summary()
        e = fit.stan_variable("effetto_vr")
        righe.append({"schema": sc, "analisi": an, "effetto_vr": np.median(e),
                      "q2.5": np.quantile(e, 0.025), "q97.5": np.quantile(e, 0.975),
                      "divergenze": int(np.sum(fit.divergences)),
                      "rhat_max": s["R_hat"].max(), "ess_min": s["ESS_bulk"].min()})
        fits[(sc, an)] = fit
        effetti[(sc, an)] = e
tab = pd.DataFrame(righe)
print(tab.round(4).to_string(index=False))

# --- Previsione e causalità sono domande diverse: LOO --------------------------------------------
for sc in SCHEMI:
    confronto = az.compare({an: az.from_cmdstanpy(fits[(sc, an)], log_likelihood="log_lik")
                            for an in covariate}, round_to=None)
    print(f"LOO, disegno {sc}:")
    print(confronto[["elpd", "se", "elpd_diff", "dse", "p"]].astype(float)
          .to_string(float_format=lambda v: f"{v:.1f}"))

# --- Grafico: DAG a sinistra, effetto di VR stimato a destra -------------------------------------
fig, (ax0, ax) = nuova_figura(24, 9, ncols=2, gridspec_kw={"width_ratios": [1, 1.5]})
nodi = {"suolo, pendenza\n(pre)": (0.5, 0.88), "VR / FR": (0.1, 0.15), "NDVI\n(post)": (0.5, 0.48),
        "resa": (0.9, 0.15)}
for n, (x, y) in nodi.items():
    ax0.text(x, y, n, ha="center", va="center", fontsize=9,
             bbox=dict(boxstyle="round", fc="white", ec="#888888", lw=0.6))


def freccia(a, b, tratteggio=False, col="#555555"):
    ax0.annotate("", xy=nodi[b], xytext=nodi[a],
                 arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, shrinkA=22, shrinkB=22,
                                 ls="--" if tratteggio else "-"))


freccia("suolo, pendenza\n(pre)", "resa")
freccia("suolo, pendenza\n(pre)", "NDVI\n(post)")
freccia("VR / FR", "NDVI\n(post)")
freccia("NDVI\n(post)", "resa")
freccia("VR / FR", "resa")
freccia("suolo, pendenza\n(pre)", "VR / FR", tratteggio=True, col=COL_ACCENTO)
ax0.text(0.0, 0.62, "solo nei dati\nosservazionali", color=COL_ACCENTO, fontsize=8)
ax0.set_xlim(-0.05, 1.1)
ax0.set_ylim(0, 1)
ax0.axis("off")
ax0.set_title("Ipotesi causali (DAG)")

etichette = {"naive": "nessun aggiustamento", "pre": "suolo + pendenza",
             "con_ndvi": "suolo + pendenza + NDVI"}
colori = {"randomizzato": COL_DATI, "osservazionale": COL_ACCENTO}
for i, an in enumerate(covariate):
    for j, sc in enumerate(SCHEMI):
        yy = 2 - i + (0.15 if j == 0 else -0.15)
        e = effetti[(sc, an)]
        ax.plot(np.quantile(e, [0.025, 0.975]), [yy, yy], color=colori[sc], lw=1)
        ax.plot(np.median(e), yy, "o", color=colori[sc], ms=4)
ax.text(np.quantile(effetti[("randomizzato", "naive")], 0.975) + 0.03, 2.15, "randomizzato",
        color=COL_DATI, fontsize=8, va="center")
ax.text(np.quantile(effetti[("osservazionale", "naive")], 0.975) + 0.03, 1.85, "osservazionale",
        color=COL_ACCENTO, fontsize=8, va="center")
ax.axvline(0.36, color=COL_DATI, lw=0.7, ls="--")
ax.axvline(0.20, color=COL_DATI, lw=0.7, ls=":")
ax.text(0.36, 2.55, " totale 0,36", fontsize=8, color=COL_DATI)
ax.text(0.20, 2.55, "diretto 0,20 ", fontsize=8, color=COL_DATI, ha="right")
ax.set_yticks([2, 1, 0])
ax.set_yticklabels([etichette[a] for a in covariate])
ax.set_ylim(-0.5, 2.75)
ax.set_xlabel("effetto di VR rispetto a FR (t/ha), mediana e 95%")
ax.set_title("Effetto di VR con tre insiemi di covariate")
fig.suptitle("Aggiustare per suolo e pendenza recupera l'effetto totale; aggiungere l'NDVI "
             "ne toglie una parte", x=0.01, ha="left", fontsize=11)
assi_range(ax, [-0.1, 1.4], [0, 2])
salva_figura(fig, "cap44")
