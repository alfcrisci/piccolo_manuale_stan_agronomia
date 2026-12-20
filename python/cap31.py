"""Capitolo 31 - Conteggi con molti zeri: Poisson zero-inflazionata (versione CmdStanPy).

Dati: agridat::beall.webworms, larve di Loxostege contate in 1300 unità di un campo di bietola,
4 trattamenti insetticidi (T1 nessuno, T2 contatto, T3 arseniato di piombo, T4 entrambi) in
blocchi (Beall, 1940). Esportati da R (R/esporta_csv/cap31.R) in dati/python/cap31_webworms.csv
con gli indici 1..K di trattamento e blocco.
Modello: stan/31_zero_inflazionata.stan, lo stesso del capitolo (zi = 0 Poisson, zi = 1 ZIP).
Uso, dalla cartella del progetto:  python python/cap31.py
"""
import arviz as az
import numpy as np
import pandas as pd
import statsmodels.api as sm

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap31_webworms.csv")
print(f"Quota di zeri: {np.mean(dat['y'] == 0):.4f}")
print(dat.groupby("trt")["y"].agg(media="mean", varianza="var",
                                  zeri=lambda v: np.mean(v == 0)).round(4))
trattamenti = sorted(dat["trt"].unique())

# --- Riferimento frequentista (come pscl::zeroinfl(y ~ trt | trt)) -------------------------------
X = sm.add_constant(pd.get_dummies(dat["trt"], drop_first=True, dtype=float))
zip_mf = sm.ZeroInflatedPoisson(dat["y"], X, exog_infl=X, inflation="logit").fit(
    method="bfgs", maxiter=500, disp=0)
print("ZIP a massima verosimiglianza (statsmodels; 'inflate_' = parte degli zeri):")
print(pd.DataFrame({"stima": zip_mf.params, "es": zip_mf.bse}).round(5))
print(f"log-verosimiglianza: {zip_mf.llf:.1f}")

# --- Stima con Stan: Poisson contro ZIP ----------------------------------------------------------
lista = {"N": len(dat), "J": 4, "B": int(dat["blk_i"].max()),
         "trt": dat["trt_i"].to_numpy(), "blk": dat["blk_i"].to_numpy(), "y": dat["y"].to_numpy()}
mod = modello("31_zero_inflazionata")
fit_p = campiona(mod, {**lista, "zi": 0})
fit_zip = campiona(mod, {**lista, "zi": 1})
for nome, f in (("Poisson", fit_p), ("ZIP", fit_zip)):
    rh = f.summary()["R_hat"].drop("lp__").dropna()
    print(f"{nome}: ", end="")
    diagnostica(f)
    print(f"  R-hat massimo: {rh.max():.4f}")
print(riassunto(fit_zip, ["theta", "media_attesa", "p_zero"]))
oss = dat.groupby("trt_i")["y"].apply(lambda v: np.mean(v == 0)).to_numpy()
print("Zeri osservati per trattamento:", np.round(oss, 3))
print("Zeri previsti, Poisson:", np.round(fit_p.stan_variable("p_zero").mean(axis=0), 3))
print("Zeri previsti, ZIP:    ", np.round(fit_zip.stan_variable("p_zero").mean(axis=0), 3))

loo_p = az.loo(az.from_cmdstanpy(fit_p, log_likelihood="log_lik"))
loo_z = az.loo(az.from_cmdstanpy(fit_zip, log_likelihood="log_lik"))
d = loo_p.elpd_i - loo_z.elpd_i
print(f"LOO: elpd ZIP {loo_z.elpd:.1f}, Poisson {loo_p.elpd:.1f}; differenza Poisson - ZIP "
      f"{float(d.sum()):.1f} (se {float(d.std() * np.sqrt(d.size)):.1f})")

# --- Grafico: media attesa e zeri strutturali per trattamento ------------------------------------
nomi = {"T1": "T1 nessuno", "T2": "T2 contatto", "T3": "T3 arseniato", "T4": "T4 entrambi"}
fig, assi = nuova_figura(16, 7, ncols=2, sharey=True)
for ax, var, xlab, titolo in ((assi[0], "media_attesa", "larve attese per unità",
                               "Media attesa"),
                              (assi[1], "theta", "probabilità di zero strutturale",
                               "Zeri in eccesso")):
    draws = fit_zip.stan_variable(var)
    q = np.quantile(draws, [0.05, 0.5, 0.95], axis=0)
    yy = np.arange(4)[::-1]
    ax.hlines(yy, q[0], q[2], color="#999999", lw=1.2)
    ax.plot(q[1], yy, "o", color=COL_DATI, ms=4)
    ax.plot(q[1, 0], yy[0], "o", color=COL_ACCENTO, ms=4.5)
    ax.set_xlabel(xlab)
    ax.set_title(titolo, fontsize=9.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.spines["bottom"].set_bounds(q[0].min(), q[2].max())
assi[0].set_yticks(np.arange(4)[::-1], [nomi[t] for t in trattamenti])
fig.suptitle("Gli insetticidi riducono le larve; la quota di zeri strutturali (≈ 0,2) "
             "resta simile", x=0.02, ha="left", fontsize=10.5, color=COL_DATI)
salva_figura(fig, "cap31")
