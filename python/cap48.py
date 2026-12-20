"""Capitolo 48 - Sensibilità alle priors e robustezza (versione CmdStanPy).

Dati simulati: dati/48_differenze_appaiate.csv (differenze VR - FR per blocco in tre scenari:
A con 4 blocchi, B con 20, C con 4 e effetto negativo), lo stesso file del capitolo.
Modelli: stan/48_priori_predittiva.stan (predittiva a priori, fixed_param) e
stan/48_sensibilita_priori.stan (prior a mistura su delta), gli stessi del capitolo.
Uso, dalla cartella del progetto:  python python/cap48.py
"""
import cmdstanpy
import numpy as np
import pandas as pd
from scipy import stats

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, leggi_csv, modello,
                    nuova_figura, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
cmdstanpy.disable_logging()

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("48_differenze_appaiate.csv")
print(dat.groupby("scenario")["differenza_t_ha"].agg(blocchi="size", media="mean", ds="std")
      .round(3))
diff = {sc: dat.loc[dat["scenario"] == sc, "differenza_t_ha"].to_numpy() for sc in "ABC"}

# --- Riferimento frequentista (t.test appaiato sulle differenze) ----------------------------------
for sc in "ABC":
    tt = stats.ttest_1samp(diff[sc], 0)
    ic = tt.confidence_interval(0.95)
    print(f"t-test {sc}: media {diff[sc].mean():.3f}  IC 95% [{ic.low:.3f}, {ic.high:.3f}]  "
          f"p {tt.pvalue:.3f}")

# --- Le cinque priors ----------------------------------------------------------------------------
priori = pd.DataFrame({
    "prior": ["debole", "conservativa", "favorevole", "sfavorevole", "mistura"],
    "m1": [0, 0, 0.30, -0.20, 0.30], "s1": [1, 0.20, 0.15, 0.15, 0.15],
    "peso": [1, 1, 1, 1, 0.8], "m2": 0.0, "s2": 1.0})

# --- Prima dei dati: predittiva a priori e conflitto ----------------------------------------------
m_pp = modello("48_priori_predittiva")


def conflitto(d, pr):
    pp = m_pp.sample(data={"N": len(d), "scala_sigma": 0.6,
                           **{k: float(pr[k]) for k in ("m1", "s1", "peso", "m2", "s2")}},
                     fixed_param=True, chains=1, iter_sampling=20000, seed=123,
                     show_progress=False)
    media_rep = pp.stan_variable("media_rep")
    return 2 * min(np.mean(media_rep <= d.mean()), np.mean(media_rep >= d.mean()))  # bilaterale


print("Coda predittiva a priori, scenario C:",
      dict(zip(priori["prior"], [round(float(conflitto(diff["C"], r)), 3) for _, r in priori.iterrows()])))

# --- Stima con Stan ------------------------------------------------------------------------------
m48 = modello("48_sensibilita_priori")
economia = {"scala_sigma": 0.6, "prezzo": 260,
            "costo_diff": (35 - 12) - 1.20 * (180 - 125),      # = -43 EUR/ha
            "soglia": 0.2}


def stima(d, pr):
    return campiona(m48, {"N": len(d), "d": d, **economia,
                          **{k: float(pr[k]) for k in ("m1", "s1", "peso", "m2", "s2")}},
                    adapt_delta=0.95)


def sintesi(fit):
    dl = fit.stan_variable("delta")
    s = fit.summary().loc[["delta", "sigma_d"]]
    return {"mediana": np.median(dl), "q2.5": np.quantile(dl, 0.025),
            "q97.5": np.quantile(dl, 0.975), "P_VR": fit.stan_variable("vr_migliore").mean(),
            "P_ril": fit.stan_variable("rilevante").mean(),
            "P_marg": np.mean(fit.stan_variable("margine_medio") > 0),
            "P_marg_nuovo": np.mean(fit.stan_variable("margine_nuovo") > 0),
            "peso_post": fit.stan_variable("peso_post").mean(),
            "diverg": int(np.sum(fit.divergences)), "rhat": s["R_hat"].max(),
            "ess": min(s["ESS_bulk"].min(), s["ESS_tail"].min())}


ris = pd.DataFrame([{"scenario": sc, "prior": r["prior"], **sintesi(stima(diff[sc], r))}
                    for sc in "ABC" for _, r in priori.iterrows()])
print(ris.round(3).to_string())

# --- Perché la mistura non scarta la prior in conflitto: i 4 blocchi di C ripetuti ----------------
prova = pd.concat([priori.iloc[[0, 2, 4]],
                   pd.DataFrame([{"prior": "mistura prudente", "m1": 0.30, "s1": 0.15,
                                  "peso": 0.5, "m2": 0.0, "s2": 0.5}])], ignore_index=True)
blocchi = pd.DataFrame([{"blocchi": 4 * k, "prior": r["prior"],
                         **sintesi(stima(np.tile(diff["C"], k), r))}
                        for k in (1, 2, 3, 5, 10) for _, r in prova.iterrows()])
print(blocchi[["blocchi", "prior", "mediana", "P_VR", "peso_post", "diverg"]].round(3).to_string())

# --- Grafico: intervalli di delta per prior e scenario (sopra), blocchi ripetuti (sotto) ---------
fig, (ax, ax2) = nuova_figura(16, 16, nrows=2, gridspec_kw={"height_ratios": [1.4, 1]})
y = 0
etichette, pos = [], []
for sc in "ABC":
    for _, r in ris[ris["scenario"] == sc].iterrows():
        col = COL_ACCENTO if r["prior"] == "mistura" else COL_DATI
        ax.plot([r["q2.5"], r["q97.5"]], [y, y], color=col, lw=1)
        ax.plot(r["mediana"], y, "o", color=col, ms=3.5)
        ax.text(1.0, y, f"{r['P_VR']:.2f}".replace(".", ","), fontsize=8, va="center",
                color=col)
        etichette.append(f"{sc}: {r['prior']}")
        pos.append(y)
        y -= 1
    y -= 0.8
ax.text(1.0, 1.0, "P(VR migliore)", fontsize=8, va="center", color=COL_DATI)
ax.axvline(0, color=COL_DATI, lw=0.5)
ax.set_yticks(pos)
ax.set_yticklabels(etichette, fontsize=8)
ax.set_xlim(-0.8, 1.25)
ax.set_xticks([-0.75, -0.5, -0.25, 0, 0.25, 0.5])
ax.set_xlabel("Δ = VR − FR (t/ha), mediana e intervallo al 95%")
ax.set_title("Con 4 blocchi decide la prior; con 20 blocchi tutte concordano")
assi_range(ax, [-0.8, 0.6], [min(pos), max(pos)])

colori = {"debole": COL_DATI, "favorevole": "#0072B2", "mistura": COL_ACCENTO,
          "mistura prudente": "#E69F00"}
for p, col in colori.items():
    s = blocchi[blocchi["prior"] == p]
    ax2.plot(s["blocchi"], s["P_VR"], "-o", color=col, ms=3, lw=1.2)
    ax2.text(3.2, s["P_VR"].iloc[0], p, color=col, fontsize=8, va="center", ha="right")
ax2.set_xticks([4, 8, 12, 20, 40])
ax2.set_xlim(-8, 42)
ax2.set_xlabel("blocchi (i 4 blocchi dello scenario C ripetuti)")
ax2.set_ylabel("P(VR migliore)")
ax2.set_title("La mistura standard si arrende ai dati solo dopo circa 20 blocchi")
assi_range(ax2, [4, 40], [0, 1])
salva_figura(fig, "cap48")
