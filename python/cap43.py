"""Capitolo 43 - Dati mancanti non casuali (versione CmdStanPy).

Dati simulati: dati/43_dati_mancanti.csv (frumento duro, 30 blocchi x 3 trattamenti FR, VR, ZR;
49 parcelle raccolte su 90), lo stesso file del capitolo. La colonna verifica_resa_t_ha serve
solo al controllo finale e non entra mai nei modelli.
Modelli: stan/43_dati_mancanti_mar.stan (solo parcelle raccolte) e stan/43_dati_mancanti.stan
(modello di selezione con gamma1 fissato per scenari), gli stessi del capitolo.
Uso, dalla cartella del progetto:  python python/cap43.py
"""
import cmdstanpy
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
cmdstanpy.disable_logging()

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("43_dati_mancanti.csv")
dat["trattamento"] = pd.Categorical(dat["trattamento"], categories=["FR", "VR", "ZR"])
print(pd.crosstab(dat["trattamento"], dat["osservata"], rownames=["trattamento"],
                  colnames=["raccolta"]))
print(f"quota di parcelle perse: {np.mean(dat['osservata'] == 0):.4f}")
print(dat.groupby("trattamento", observed=True)["resa_t_ha"].mean().round(4))

# --- Riferimento frequentista (come lmer(resa ~ trattamento + (1 | blocco)) sulle raccolte) ------
racc = dat[dat["osservata"] == 1].reset_index(drop=True)
mf = smf.mixedlm("resa_t_ha ~ trattamento", data=racc, groups=racc["blocco"]).fit(reml=True)
print(pd.DataFrame({"stima": mf.fe_params, "se": mf.bse_fe}).round(4))

# --- Stima con Stan: analisi MAR -----------------------------------------------------------------
fit_mar = campiona(modello("43_dati_mancanti_mar"),
                   {"N": len(racc), "B": 30, "K": 3,
                    "tratt": racc["trattamento"].cat.codes.to_numpy() + 1,
                    "blocco": racc["blocco"].to_numpy(), "resa": racc["resa_t_ha"].to_numpy()})
diagnostica(fit_mar)
print(riassunto(fit_mar, ["VR_FR", "ZR_FR", "sigma", "s_blocco"]))

# --- Stima con Stan: modello di selezione per scenari di gamma1 ----------------------------------
mnar = modello("43_dati_mancanti")
base = {"N": len(dat), "B": 30, "K": 3, "tratt": dat["trattamento"].cat.codes.to_numpy() + 1,
        "blocco": dat["blocco"].to_numpy(), "oss": dat["osservata"].to_numpy(),
        "resa": np.where(dat["osservata"] == 1, dat["resa_t_ha"].fillna(0), 0)}   # 0 = segnaposto
scenari = [-1.5, -0.75, 0, 0.75, 1.5]
righe, campioni = [], {}
for g in scenari:
    fit = campiona(mnar, {**base, "gamma1": g}, adapt_delta=0.99, iter_sampling=2000)
    s = fit.summary()
    d = fit.stan_variable("VR_FR")
    campioni[g] = d
    righe.append({"gamma1": g, "VR_FR": np.median(d), "q2.5": np.quantile(d, 0.025),
                  "q97.5": np.quantile(d, 0.975), "P_VR_meglio": np.mean(d > 0),
                  "ZR_FR": fit.stan_variable("ZR_FR").mean(),
                  "resa_perse": fit.stan_variable("media_perse").mean(),
                  "divergenze": int(np.sum(fit.divergences)),
                  "rhat_max": s["R_hat"].max(), "ess_min": s["ESS_bulk"].min()})
tab = pd.DataFrame(righe)
print(tab.round(4).to_string(index=False))

# --- Controllo possibile solo con dati simulati ---------------------------------------------------
vero = dat.groupby("trattamento", observed=True)["verifica_resa_t_ha"].mean()
print(f"Verità: VR - FR sulle 90 parcelle complete = {vero['VR'] - vero['FR']:.3f} t/ha; "
      f"resa media vera delle parcelle perse = "
      f"{dat.loc[dat['osservata'] == 0, 'verifica_resa_t_ha'].mean():.2f} t/ha")

# --- Grafico: VR - FR nei cinque scenari ---------------------------------------------------------
d_mar = fit_mar.stan_variable("VR_FR")
fig, ax = nuova_figura(16, 9)
q50 = np.quantile(d_mar, [0.25, 0.75])
ax.axhspan(q50[0], q50[1], color="#dddddd", lw=0)
ax.text(1.75, np.median(d_mar), "MAR\n(50%)", color="#888888", fontsize=8, va="center")
ax.axhline(0, color=COL_DATI, lw=0.5)
v = vero["VR"] - vero["FR"]
ax.axhline(v, color=COL_ACCENTO, lw=0.8, ls="--")
ax.text(-2.08, v + 0.03, f"valore di\ngenerazione\n{v:.2f} t/ha".replace(".", ","), va="bottom",
        color=COL_ACCENTO, fontsize=8)
for g in scenari:
    d = campioni[g]
    ax.plot([g, g], np.quantile(d, [0.025, 0.975]), color=COL_DATI, lw=0.8)
    ax.plot([g, g], np.quantile(d, [0.25, 0.75]), color=COL_DATI, lw=2.5)
    ax.plot(g, np.median(d), "o", color="white", mec=COL_DATI, ms=5)
    ax.text(g, -0.72, f"{np.mean(d > 0):.2f}".replace(".", ","), fontsize=8, color=COL_DATI,
            ha="center", va="center")
ax.text(-1.68, -0.72, "P(VR > FR):", fontsize=8, color=COL_DATI, va="center", ha="right")
ax.set_xticks(scenari)
ax.set_xticklabels(["−1,5\nallettamento", "−0,75", "0", "0,75", "1,5\nristagno"])
ax.set_xlim(-2.1, 2.0)
ax.set_ylim(-0.8, 0.85)
ax.set_yticks([-0.5, -0.25, 0, 0.25, 0.5, 0.75])
ax.set_xlabel("gamma1: log-odds di raccolta per 1 t/ha di resa in più")
ax.set_ylabel("VR − FR (t/ha)")
ax.set_title("Il segno di VR − FR dipende dall'ipotesi su quali parcelle si sono perse")
assi_range(ax, scenari, [min(np.quantile(campioni[-1.5], 0.025), -0.6),
                         np.quantile(campioni[1.5], 0.975)])
salva_figura(fig, "cap43")
