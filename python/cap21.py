"""Capitolo 21 - Prove multi-ambiente (versione CmdStanPy).

Dati: agricolae::plrv, resa (t/ha) di 28 cloni di patata in 6 ambienti del Perù, 3 repliche,
esportati da R in dati/python/cap21_plrv.csv (gen e amb: indici dei fattori di R).
Modello: stan/21_multi_ambiente.stan, lo stesso del capitolo (sd residua per ambiente con
gerarchia sui log; adapt_delta = 0.99, max_treedepth = 12).
Uso, dalla cartella del progetto:  python python/cap21.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap21_plrv.csv", dtype={"Genotype": str})   # "319.20" resta testo
cloni = dat.drop_duplicates("gen").sort_values("gen")["Genotype"].tolist()
ambienti = dat.drop_duplicates("amb").sort_values("amb")["Locality"].tolist()
print("sd della resa per ambiente:")
print(dat.groupby("Locality")["Yield"].std(ddof=1).round(3))

# --- Riferimento frequentista: lmer(Yield ~ 0 + Genotype + (1|Locality) + (1|Genotype:Locality)
#     + (1|Locality:Rep)) con REML; in statsmodels: gruppi = ambienti, componenti di varianza
#     per clone x ambiente e replica entro ambiente.
mm = smf.mixedlm("Yield ~ 0 + C(Genotype)", data=dat, groups="Locality", re_formula="1",
                 vc_formula={"clone_x_amb": "0 + C(Genotype)", "rep": "0 + C(Rep)"})
rif = mm.fit(reml=True, method=["lbfgs"])
sd_vc = dict(zip(mm.exog_vc.names, np.sqrt(rif.vcomp)))
print(f"MixedLM (REML): sd ambiente {np.sqrt(rif.cov_re.iloc[0, 0]):.3f}, "
      f"clone x ambiente {sd_vc['clone_x_amb']:.3f}, replica {sd_vc['rep']:.3f}, "
      f"residua {np.sqrt(rif.scale):.3f}")
print("Riferimento R (lme4, dal capitolo): Genotype:Locality 6.8064, Locality:Rep 1.4407, "
      "Locality 16.9812, Residual 6.0854")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("21_multi_ambiente")
fit = campiona(mod, {"N": len(dat), "G": 28, "A": 6, "R": 3, "gen": dat["gen"].to_numpy(),
                     "anno": dat["amb"].to_numpy(), "blk": dat["Rep"].to_numpy(),
                     "y": dat["Yield"].to_numpy()},
               adapt_delta=0.99, max_treedepth=12)
diagnostica(fit)
print(riassunto(fit, ["s_a", "s_ga", "s_b", "sigma", "rapporto_GA_G"]))
sigma = fit.stan_variable("sigma")
print(pd.DataFrame({"ambiente": ambienti, "sd_residua": sigma.mean(0).round(3)})
      .to_string(index=False))

# --- Grafico: medie dei cloni ordinate, con intervallo al 95% ------------------------------------
mu = fit.stan_variable("mu")
med = np.median(mu, axis=0)
ordine = np.argsort(med)
q = np.quantile(mu, [0.025, 0.975], axis=0)
fig, ax = nuova_figura(16, 14)
for riga, g in enumerate(ordine):
    testimone = cloni[g] in ("Canchan", "Desiree", "Unica")    # varietà commerciali
    col = COL_ACCENTO if testimone else COL_DATI
    ax.plot([q[0, g], q[1, g]], [riga, riga], color=col, lw=1, alpha=0.7)
    ax.plot(med[g], riga, "o", color=col, ms=3.5)
ax.set_yticks(range(28), [cloni[g] for g in ordine], fontsize=7.5)
for etichetta in ax.get_yticklabels():
    if etichetta.get_text() in ("Canchan", "Desiree", "Unica"):
        etichetta.set_color(COL_ACCENTO)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.text(q[0].min(), 26.5, "in rosso: varietà commerciali\nbarre: intervallo al 95%",
        color="#777777", fontsize=8, va="center")
ax.set_xlabel("resa media del clone (t/ha)")
semi = np.mean((q[1] - q[0]) / 2)
ax.set_title(f"Patata, 28 cloni: medie incerte (±{semi:.0f} t/ha) perché gli ambienti sono solo 6")
ax.spines["bottom"].set_bounds(q.min(), q.max())
salva_figura(fig, "cap21")
