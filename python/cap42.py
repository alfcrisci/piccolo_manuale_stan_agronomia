"""Capitolo 42 - Dalla posteriori alla decisione: margine e rischio (versione CmdStanPy).

Dati simulati: dati/42_margine.csv (frumento duro, 6 blocchi, strategie FR, VR, ZR) e
dati/42_parametri_economici.csv (dose di azoto e costi operativi), gli stessi file del capitolo.
Modello: stan/42_decisione_economica.stan, lo stesso del capitolo (economia nelle generated
quantities; uno scenario di prezzo nuovo si calcola con generate_quantities, senza ristimare).
Uso, dalla cartella del progetto:  python python/cap42.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, COL_TRATT, assi_range, campiona, diagnostica,
                    leggi_csv, modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("42_margine.csv")
eco = leggi_csv("42_parametri_economici.csv")
print(eco)
strategie = list(eco["trattamento"])                      # FR, VR, ZR nell'ordine del file
dat["trattamento"] = pd.Categorical(dat["trattamento"], categories=strategie)
print(dat.groupby("trattamento", observed=True)["resa_t_ha"].mean())

# --- Riferimento frequentista (come lm(resa ~ trattamento + factor(blocco)) in R) -----------------
m = smf.ols("resa_t_ha ~ trattamento + C(blocco)", data=dat).fit()
print(pd.DataFrame({"stima": m.params, "se": m.bse, "t": m.tvalues, "p": m.pvalues})
      .loc[["trattamento[T.VR]", "trattamento[T.ZR]"]].round(4))

# --- Stima con Stan ------------------------------------------------------------------------------
dati_stan = {"N": len(dat), "K": 3, "B": 6, "y": dat["resa_t_ha"].to_numpy(),
             "tratt": dat["trattamento"].cat.codes.to_numpy() + 1,
             "blocco": dat["blocco"].to_numpy(),
             "prezzo": 260, "sd_log_prezzo": 0.18, "costo_N": 1.20,
             "dose_N": eco["dose_N_kg_ha"].to_numpy(),
             "costo_oper": eco["costo_oper_eur_ha"].to_numpy(),
             "soglia_margine": 1000}
mod = modello("42_decisione_economica")
fit = campiona(mod, dati_stan)
diagnostica(fit)
tab = riassunto(fit, ["mu", "sigma", "tau", "margine_medio", "margine_nuovo", "delta_VR_FR"])
print(tab)
print(f"R-hat massimo {tab['rhat'].max():.3f}; ESS bulk minimo {tab['ess_bulk'].min():.0f}")

# --- Margine medio e margine di una parcella nuova ------------------------------------------------
Mm = fit.stan_variable("margine_medio")
Mn = fit.stan_variable("margine_nuovo")
print(pd.DataFrame([Mm.std(axis=0, ddof=1), Mn.std(axis=0, ddof=1)],
                   index=["sd_medio", "sd_nuovo"], columns=strategie).round(1))
print(f"P(VR > FR): margine medio {np.mean(Mm[:, 1] > Mm[:, 0]):.4f}; "
      f"parcella nuova {np.mean(Mn[:, 1] > Mn[:, 0]):.4f}")


# --- Rischio, avversione al rischio, rimpianto ---------------------------------------------------
def ec(x, a):
    """Equivalente certo con utilità esponenziale (CARA), coefficiente a in 1/(EUR/ha)."""
    return x.mean() - np.log(np.mean(np.exp(-a * (x - x.mean())))) / a


def cvar(x, q=0.10):
    """Media del 10% dei casi peggiori."""
    return x[x <= np.quantile(x, q)].mean()


migliore = fit.stan_variable("migliore").astype(int)
rischio = pd.DataFrame({
    "media": Mn.mean(axis=0),
    "P_sotto_1000": fit.stan_variable("sotto_soglia").mean(axis=0),
    "CVaR10": [cvar(Mn[:, k]) for k in range(3)],
    "EC_a0.001": [ec(Mn[:, k], 0.001) for k in range(3)],
    "EC_a0.005": [ec(Mn[:, k], 0.005) for k in range(3)],
    "P_migliore": [np.mean(migliore == k + 1) for k in range(3)],
    "rimpianto": fit.stan_variable("rimpianto").mean(axis=0)}, index=strategie)
print(rischio.round(3))
evpi = Mn.max(axis=1).mean() - Mn.mean(axis=0).max()
print(f"EVPI = {evpi:.2f} EUR/ha (uguale al rimpianto atteso di VR)")

# --- Cambiare i prezzi senza ristimare -----------------------------------------------------------
scenario = {**dati_stan, "prezzo": 400}                    # granella a 400 EUR/t
gq = mod.generate_quantities(data=scenario, previous_fit=fit, seed=123, show_console=False)
Mm4 = gq.stan_variable("margine_medio")
print(f"Prezzo 400 EUR/t: dM_VR_FR = {np.mean(Mm4[:, 1] - Mm4[:, 0]):.2f} EUR/ha; "
      f"P(VR meglio) = {np.mean(Mm4[:, 1] > Mm4[:, 0]):.4f}")

# --- Grafico: margine di una parcella nuova per strategia ----------------------------------------
fig, axs = nuova_figura(16, 11, nrows=3, sharex=True)
bordi = np.arange(500, 2950, 40)
for k, (ax, s) in enumerate(zip(axs, strategie)):
    ax.hist(np.clip(Mn[:, k], bordi[0], bordi[-1]), bins=bordi, color=COL_TRATT[s], alpha=0.85)
    alto = ax.get_ylim()[1]
    ax.axvline(1000, color="#888888", lw=0.7, ls="--")
    ax.axvline(rischio.loc[s, "media"], color=COL_DATI, lw=1)
    ax.axvline(rischio.loc[s, "CVaR10"], color=COL_ACCENTO, lw=1)
    ax.text(2900, alto * 0.25, s, color=COL_TRATT[s], fontsize=11, fontweight="bold",
            ha="right")
    ax.text(2250, alto * 0.95,
            f"media {rischio.loc[s, 'media']:.0f} €/ha\n"
            f"P(M < 1000) = {rischio.loc[s, 'P_sotto_1000']:.2f}\n"
            f"CVaR 10% = {rischio.loc[s, 'CVaR10']:.0f} €/ha".replace("0.", "0,"),
            fontsize=8, va="top", color=COL_DATI)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
axs[2].set_xlabel("margine parziale di una parcella nuova (€/ha)")
axs[0].set_title("VR ha il margine atteso più alto, ma le tre distribuzioni quasi si "
                 "sovrappongono\n"
                 "(linea nera: media; rossa: CVaR 10%, media del 10% peggiore; "
                 "tratteggio: 1000 €/ha)", fontsize=10)
for ax in axs:
    ax.spines["bottom"].set_bounds(500, 2900)
salva_figura(fig, "cap42")
