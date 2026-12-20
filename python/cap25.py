"""Capitolo 25 - Trend gerarchico: più stati (versione CmdStanPy).

Dati: agridat::nass.wheat, resa del frumento 1980-2011 in 6 stati delle Grandi Pianure, in t/ha
(x 0,06725), esportati da R in dati/python/cap25_pianure.csv (loc: stati in ordine alfabetico).
Modello: stan/25_trend_gerarchico.stan, lo stesso del capitolo (adapt_delta = 0.95).
Uso, dalla cartella del progetto:  python python/cap25.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap25_pianure.csv")
stati = dat.drop_duplicates("loc").sort_values("loc")["state"].tolist()
dat["tc"] = dat["year"] - dat["year"].mean()
print(dat.groupby("state")["y"].agg(["count", "mean"]).round(3))

# --- Riferimento frequentista: lmer(y ~ tc + (tc | state)) con REML ------------------------------
mm = smf.mixedlm("y ~ tc", data=dat, groups="state", re_formula="~tc").fit(reml=True)
print("Effetti fissi:", mm.fe_params.round(5).to_dict())
coef_stato = pd.DataFrame({s: mm.fe_params + mm.random_effects[s].values for s in stati}).T
coef_stato.columns = ["(Intercept)", "tc"]
print(coef_stato.round(5))

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("25_trend_gerarchico")
fit = campiona(mod, {"N": len(dat), "L": len(stati), "loc": dat["loc"].to_numpy(),
                     "anno": dat["year"].to_numpy(float), "y": dat["y"].to_numpy()},
               adapt_delta=0.95)
diagnostica(fit)
print(riassunto(fit, ["b0", "tau_b", "p_trend_medio_positivo", "b_nuova"]))
for v in ("b0", "tau_b", "b_nuova"):
    x = fit.stan_variable(v)
    print(f"{v}: media {x.mean():.5f}, 90% [{np.quantile(x, .05):.5f}, {np.quantile(x, .95):.5f}]")
b = fit.stan_variable("b")
separato = [np.polyfit(dat.loc[dat["state"] == s, "year"], dat.loc[dat["state"] == s, "y"], 1)[0]
            for s in stati]
print(pd.DataFrame({"stato": stati, "trend_separato": separato, "trend_gerarchico": b.mean(0),
                    "P_positivo": fit.stan_variable("trend_positivo").mean(0)})
      .round(5).to_string(index=False))

# --- Grafico: trend per stato, trend medio e trend in uno stato nuovo (intervalli al 95%) --------
righe = [(s, b[:, i], COL_DATI) for i, s in enumerate(stati)]
righe += [("trend medio", fit.stan_variable("b0"), COL_ACCENTO),
          ("stato nuovo", fit.stan_variable("b_nuova"), COL_ACCENTO)]
fig, ax = nuova_figura()
for k, (nome, x, col) in enumerate(righe):
    riga = len(righe) - 1 - k
    q = np.quantile(x, [0.025, 0.5, 0.975])
    ax.plot([q[0], q[2]], [riga, riga], color=col, lw=1.6, solid_capstyle="butt")
    ax.plot(q[1], riga, "o", color=col, ms=4.5)
    if k < len(stati):
        ax.plot(separato[k], riga, "x", color="#999999", ms=4)
ax.axvline(0, color="#888888", lw=0.6)
ax.set_yticks(range(len(righe)), [r[0] for r in righe][::-1])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.text(0.045, 5.0, "× trend stimato\nstato per stato", color="#999999", fontsize=8,
        va="center")
ax.text(0.045, 3.4, "punto e barra:\nmodello gerarchico\n(mediana, 95%)", color=COL_DATI,
        fontsize=8, va="center")
ax.set_xlabel("trend della resa (t/ha per anno)")
ax.set_title("Frumento dal 1980: +14 kg/ha all'anno; stato nuovo molto incerto")
salva_figura(fig, "cap25")
