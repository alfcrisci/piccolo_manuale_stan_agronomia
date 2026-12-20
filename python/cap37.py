"""Capitolo 37 - Mitscherlich e lineare-plateau a confronto (versione CmdStanPy).

Dati: agridat::engelstad.nitro, mais in Tennessee: 2 località x 5 anni, 6 dosi di azoto da 0 a
335 kg/ha (Engelstad e Parks, 1971); esportati da R (R/esporta_csv/cap37.R) in
dati/python/cap37_engelstad.csv con campo = località x anno (indici 1..10 come in R) e x = N/100.
Modelli: stan/37_mitscherlich.stan e stan/37_lineare_plateau.stan, gli stessi del capitolo.
Uso, dalla cartella del progetto:  python python/cap37.py
"""
import arviz as az
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap37_engelstad.csv")
campi = dat.drop_duplicates("campo_i").sort_values("campo_i")["campo"].to_list()
lista = {"N": len(dat), "F": 10, "campo": dat["campo_i"].to_numpy(), "x": dat["x"].to_numpy(),
         "y": dat["yield"].to_numpy(dtype=float)}

# --- Riferimento frequentista --------------------------------------------------------------------
# Il capitolo non ne ha uno; l'equivalente più vicino è un nls() per campo e il confronto con
# l'AIC. I due modelli hanno 3 parametri per campo, quindi l'AIC dipende solo dalla somma dei
# quadrati residui.
def mitscherlich(x, A, B, c):
    return A - (A - B) * np.exp(-c * x)


def lin_plateau(x, a, b, x0):
    return a + b * np.minimum(x, x0)


rss = {"Mitscherlich": 0.0, "lineare-plateau": 0.0}
falliti = {"Mitscherlich": 0, "lineare-plateau": 0}
for f in range(1, 11):
    d = dat[dat["campo_i"] == f]
    for nome, fun, p0 in (("Mitscherlich", mitscherlich, [d["yield"].max(), d["yield"].min(), 1.5]),
                          ("lineare-plateau", lin_plateau, [d["yield"].min(), 20, 1.2])):
        try:
            par, _ = curve_fit(fun, d["x"], d["yield"], p0=p0, maxfev=20000)
            rss[nome] += np.sum((d["yield"] - fun(d["x"], *par)) ** 2)
        except RuntimeError:
            falliti[nome] += 1
n = len(dat)
for nome in rss:
    aic = n * np.log(rss[nome] / n) + 2 * (30 + 1)
    print(f"nls per campo, {nome}: somma dei quadrati {rss[nome]:.1f}, AIC {aic:.1f}, "
          f"campi non convergenti {falliti[nome]}")

# --- Stima con Stan e confronto ------------------------------------------------------------------
fit_m = campiona(modello("37_mitscherlich"), lista, adapt_delta=0.99)
fit_l = campiona(modello("37_lineare_plateau"), lista, adapt_delta=0.99, max_treedepth=12)
for nome, f in (("Mitscherlich", fit_m), ("lineare-plateau", fit_l)):
    rh = f.summary()["R_hat"].drop("lp__").dropna()
    print(f"{nome}: ", end="")
    diagnostica(f)
    print(f"  R-hat massimo: {rh.max():.4f}")
# Il gomito del lineare-plateau richiede traiettorie lunghe: con max_treedepth = 10 oltre 600
# iterazioni su 4000 toccano il limite; con 12 nessuna, a parità di stime (come nel capitolo).
print(riassunto(fit_m, ["A0", "B0", "dose_95"]))
print(riassunto(fit_l, ["a0", "plateau_kg"]))
loo_m = az.loo(az.from_cmdstanpy(fit_m, log_likelihood="log_lik"))
loo_l = az.loo(az.from_cmdstanpy(fit_l, log_likelihood="log_lik"))
d = loo_m.elpd_i - loo_l.elpd_i
print(f"LOO: elpd lineare-plateau {loo_l.elpd:.1f}, Mitscherlich {loo_m.elpd:.1f}; differenza "
      f"Mitscherlich - lineare-plateau {float(d.sum()):.1f} (se {float(d.std() * np.sqrt(d.size)):.1f})")
k = np.asarray(loo_m.pareto_k)
print("Pareto k del Mitscherlich: "
      f"<= 0,7: {int((k <= 0.7).sum())}; (0,7, 1]: {int(((k > 0.7) & (k <= 1)).sum())}; "
      f"> 1: {int((k > 1).sum())}  -> confermare con una validazione incrociata k-fold")

# --- Grafico: le due curve medie in due campi diversi --------------------------------------------
griglia = np.linspace(0, dat["x"].max(), 200)
A, Bv, c = (fit_m.stan_variable(v) for v in ("A", "Bv", "c"))
a, b, x0 = (fit_l.stan_variable(v) for v in ("a", "b", "x0"))
scelti = [campi.index("Jackson 1963"), campi.index("Knoxville 1966")]
fig, assi = nuova_figura(16, 8, ncols=2, sharey=True)
for ax, f in zip(assi, scelti):
    dd = dat[dat["campo_i"] == f + 1]
    cm = (A[:, f, None] - (A[:, f, None] - Bv[:, f, None])
          * np.exp(-c[:, f, None] * griglia)).mean(axis=0)
    cl = (a[:, f, None] + b[:, f, None] * np.minimum(griglia, x0[:, f, None])).mean(axis=0)
    ax.plot(griglia * 100, cm, color=COL_ACCENTO, lw=1.4)
    ax.plot(griglia * 100, cl, color="#888888", lw=1.4, ls="--")
    ax.plot(dd["nitro"], dd["yield"], "o", color=COL_DATI, ms=3.5)
    ax.set_title(campi[f], fontsize=9.5)
    ax.set_xlabel("azoto (kg/ha)")
    assi_range(ax, dat["nitro"], dat["yield"])
assi[0].text(200, 75, "Mitscherlich", color=COL_ACCENTO, fontsize=8.5, ha="left")
assi[0].text(150, 90, "lineare-plateau", color="#666666", fontsize=8.5, ha="right")
assi[0].set_ylabel("resa del mais (q/ha)")
fig.suptitle("Il lineare-plateau si ferma prima e prevede un po' meglio (LOO);\n"
             "dove l'azoto non serve i due modelli quasi coincidono", x=0.02, ha="left",
             fontsize=10, color=COL_DATI)
salva_figura(fig, "cap37")
