"""Capitolo 27 - Analisi spaziale di una prova di campo ed ereditabilità (versione CmdStanPy).

Dati: agridat::gilmour.serpentine, frumento in Australia del Sud, 108 varietà in 3 repliche su
un campo di 22 righe x 15 colonne (Gilmour, Cullis e Verbyla, 1997); esportati da R
(R/esporta_csv/cap27.R) in dati/python/cap27_serpentine.csv con gli indici 1..K di R.
Modello: stan/27_spaziale.stan, lo stesso del capitolo (spaziale = 0 e spaziale = 1).
Uso, dalla cartella del progetto:  python python/cap27.py
"""
import arviz as az
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from comune import (COL_DATI, campiona, diagnostica, leggi_csv, modello, nuova_figura,
                    riassunto, salva_figura)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap27_serpentine.csv")
print("Resa media per riga (la resa cambia molto da una riga all'altra):")
print(dat.groupby("row")["yield"].mean().round(4).to_string())
varieta = dat.drop_duplicates("gen_i").sort_values("gen_i")["gen"].to_list()

# --- Riferimento frequentista (come lmer di lme4) ------------------------------------------------
# statsmodels non ha effetti casuali incrociati diretti: si usa un unico gruppo e le componenti
# di varianza (vc_formula) per varietà, riga e colonna; stima REML come lmer.
dat["uno"] = 1
dat["resa"] = dat["yield"]   # "yield" è una parola riservata di Python
m0 = smf.mixedlm("resa ~ rep", dat, groups="uno", re_formula="0",
                 vc_formula={"gen": "0 + C(gen)"}).fit(reml=True)
m1 = smf.mixedlm("resa ~ rep", dat, groups="uno", re_formula="0",
                 vc_formula={"gen": "0 + C(gen)", "riga": "0 + C(row)",
                             "colonna": "0 + C(col)"}).fit(reml=True)
for nome, m in (("m0", m0), ("m1", m1)):
    sd = {k: np.sqrt(v) for k, v in zip(m.model.exog_vc.names, m.vcomp)}
    sd["residuo"] = np.sqrt(m.scale)
    print(f"{nome}: deviazioni standard REML", {k: round(v, 3) for k, v in sd.items()})
print("Riferimento R (lme4, dal capitolo): m0 gen 43.983, residuo 115.451; "
      "m1 gen 51.756, riga 24.735, colonna 109.576, residuo 51.502")

# --- Stima con Stan ------------------------------------------------------------------------------
lista = {"N": len(dat), "G": len(varieta), "R": int(dat["rep_i"].max()),
         "NR": int(dat["row"].max()), "NC": int(dat["col"].max()),
         "gen": dat["gen_i"].to_numpy(), "rep": dat["rep_i"].to_numpy(),
         "riga": dat["row"].to_numpy(), "colonna": dat["col"].to_numpy(),
         "y": dat["yield"].to_numpy(dtype=float)}
mod = modello("27_spaziale")
fit0 = campiona(mod, {**lista, "spaziale": 0}, adapt_delta=0.95)
fit1 = campiona(mod, {**lista, "spaziale": 1}, adapt_delta=0.95)
print("\nModello senza tendenze spaziali")
diagnostica(fit0)
print(riassunto(fit0, ["s_g", "s_e", "H2"]))
print("\nModello spaziale (passeggiate aleatorie lungo righe e colonne)")
diagnostica(fit1)
print(riassunto(fit1, ["s_g", "s_e", "s_r", "s_c", "H2"]))

idata0 = az.from_cmdstanpy(fit0, log_likelihood="log_lik")
idata1 = az.from_cmdstanpy(fit1, log_likelihood="log_lik")
print("\nConfronto LOO (come loo_compare):")
loo0, loo1 = az.loo(idata0), az.loo(idata1)
diff = loo1.elpd_i - loo0.elpd_i
print(f"elpd_loo spaziale {loo1.elpd:.1f}, solo blocchi {loo0.elpd:.1f}; "
      f"differenza {-float(diff.sum()):.1f} (se {float(diff.std() * np.sqrt(diff.size)):.1f}) "
      "per il modello senza tendenze")

# --- Classifiche delle varietà -------------------------------------------------------------------
vg0 = fit0.stan_variable("valore_genetico").mean(axis=0)
vg1 = fit1.stan_variable("valore_genetico").mean(axis=0)
print("\nCorrelazione di Spearman tra i ranghi senza e con modello spaziale: "
      f"{stats.spearmanr(vg0, vg1)[0]:.3f}")
top = pd.DataFrame({"varieta": varieta, "vg1": vg1}).sort_values("vg1", ascending=False)
print(top.head(10).round(4).to_string())

# --- Grafico: mappa della tendenza spaziale stimata (t_r[riga] + t_c[colonna]) -------------------
t_r = fit1.stan_variable("t_r").mean(axis=0)
t_c = fit1.stan_variable("t_c").mean(axis=0)
mappa = t_r[:, None] + t_c[None, :]
fig, ax = nuova_figura()
lim = np.abs(mappa).max()
im = ax.imshow(mappa, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto",
               extent=(0.5, lista["NC"] + 0.5, 0.5, lista["NR"] + 0.5))
cb = fig.colorbar(im, ax=ax, shrink=0.85)
cb.set_label("effetto spaziale (sd della resa)", color="#4d4d4d")
cb.outline.set_linewidth(0.3)
ax.set_xlabel("colonna del campo")
ax.set_ylabel("riga del campo")
ax.set_xticks(range(1, lista["NC"] + 1, 2))
ax.set_yticks(range(1, lista["NR"] + 1, 3))
for sp in ("left", "bottom"):
    ax.spines[sp].set_visible(False)
ax.set_title("La fertilità cambia soprattutto da una colonna all'altra", color=COL_DATI)
salva_figura(fig, "cap27")
