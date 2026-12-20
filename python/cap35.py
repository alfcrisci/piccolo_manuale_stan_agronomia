"""Capitolo 35 - Disegno alfa-lattice: blocchi incompleti (versione CmdStanPy).

Dati: agridat::john.alpha, 24 varietà di avena in un alfa-lattice: 3 repliche, ognuna divisa in
6 blocchi incompleti da 4 parcelle (John e Williams, 1995). Esportati da R
(R/esporta_csv/cap35.R) in dati/python/cap35_john_alpha.csv, con blk = interaction(rep, block)
e gli indici 1..K come in R.
Modello: stan/35_alfa_lattice.stan, lo stesso del capitolo (blocchi = 0 e blocchi = 1).
Uso, dalla cartella del progetto:  python python/cap35.py
"""
import arviz as az
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap35_john_alpha.csv")
varieta = dat.drop_duplicates("gen_i").sort_values("gen_i")["gen"].to_list()
print(f"{len(dat)} parcelle, {len(varieta)} varietà, {dat['blk_i'].max()} blocchi incompleti")

# --- Riferimento frequentista (come lm e lmer(... + (1 | rep:block))) ----------------------------
m0 = smf.ols("Q('yield') ~ C(gen) + C(rep)", dat).fit()
m1 = smf.mixedlm("Q('yield') ~ C(gen) + C(rep)", dat, groups="blk").fit(reml=True)
print(f"sigma blocchi completi (OLS): {np.sqrt(m0.scale):.4f}")
print(f"sigma alfa-lattice (MixedLM, REML): {np.sqrt(m1.scale):.4f}; "
      f"sd dei blocchi: {np.sqrt(m1.cov_re.iloc[0, 0]):.4f}")

# --- Stima con Stan e confronto ------------------------------------------------------------------
lista = {"N": len(dat), "G": len(varieta), "R": 3, "B": int(dat["blk_i"].max()),
         "gen": dat["gen_i"].to_numpy(), "rep": dat["rep_i"].to_numpy(),
         "blk": dat["blk_i"].to_numpy(), "y": dat["yield"].to_numpy()}
mod = modello("35_alfa_lattice")
fit_rcb = campiona(mod, {**lista, "blocchi": 0})
fit_alf = campiona(mod, {**lista, "blocchi": 1})
for nome, f in (("blocchi completi", fit_rcb), ("alfa-lattice", fit_alf)):
    rh = f.summary()["R_hat"].drop("lp__").dropna()
    print(f"{nome}: ", end="")
    diagnostica(f)
    print(f"  R-hat massimo: {rh.max():.4f}")
print(riassunto(fit_rcb, ["sigma", "se_diff"]))
print(riassunto(fit_alf, ["s_b", "sigma", "se_diff"]))
loo_r = az.loo(az.from_cmdstanpy(fit_rcb, log_likelihood="log_lik"))
loo_a = az.loo(az.from_cmdstanpy(fit_alf, log_likelihood="log_lik"))
d = loo_r.elpd_i - loo_a.elpd_i
print("Osservazioni con Pareto k > 0,7: blocchi completi "
      f"{int((loo_r.pareto_k > 0.7).sum())}, alfa-lattice {int((loo_a.pareto_k > 0.7).sum())}")
print(f"LOO: elpd alfa-lattice {loo_a.elpd:.1f}, blocchi completi {loo_r.elpd:.1f}; differenza "
      f"blocchi completi - alfa {float(d.sum()):.1f} (se {float(d.std() * np.sqrt(d.size)):.1f})")

# --- Grafico: medie delle prime 10 varietà con le due analisi ------------------------------------
fig, ax = nuova_figura(16, 11)
k = 10
yy = np.arange(k)[::-1]
for f, sposta, col, nome in ((fit_rcb, 0.17, "#999999", "blocchi completi"),
                             (fit_alf, -0.17, COL_ACCENTO, "alfa-lattice")):
    mu = f.stan_variable("mu")[:, :k]
    q = np.quantile(mu, [0.05, 0.5, 0.95], axis=0)
    ax.hlines(yy + sposta, q[0], q[2], color=col, lw=1.4)
    ax.plot(q[1], yy + sposta, "o", color=col, ms=3.5)
    ax.text(q[2, 0] + 0.03, yy[0] + sposta, nome, color=col, fontsize=8, va="center")
ax.set_yticks(yy, varieta[:k])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("media della varietà (t/ha), intervallo al 90%")
s_r = np.median(fit_rcb.stan_variable("sigma"))
s_a = np.median(fit_alf.stan_variable("sigma"))
ax.set_title(f"I blocchi incompleti riducono l'errore di parcella da {s_r:.2f} a {s_a:.2f} t/ha\n"
             "e correggono le medie delle varietà capitate in blocchi buoni o cattivi",
             color=COL_DATI)
salva_figura(fig, "cap35")
