"""Capitolo 41 - Più risposte insieme: resa e proteina (versione CmdStanPy).

Dati simulati: dati/41_resa_proteina.csv (frumento duro, 6 blocchi, trattamenti FR, VR, ZR; resa in
t/ha e proteina in %), lo stesso file letto dal capitolo.
Modello: stan/41_risposte_correlate.stan, lo stesso del capitolo (normale bivariata, LKJ su Cholesky).
Uso, dalla cartella del progetto:  python python/cap41.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, COL_TRATT, assi_range, campiona, diagnostica,
                    leggi_csv, modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("41_resa_proteina.csv")
dat["trattamento"] = pd.Categorical(dat["trattamento"], categories=["FR", "VR", "ZR"])
print(dat.groupby("trattamento", observed=True)[["resa_t_ha", "proteina_pct"]].mean())
r_grezza = np.corrcoef(dat["resa_t_ha"], dat["proteina_pct"])[0, 1]
scarto_resa = smf.ols("resa_t_ha ~ trattamento + C(blocco)", data=dat).fit().resid
scarto_prot = smf.ols("proteina_pct ~ trattamento + C(blocco)", data=dat).fit().resid
r_scarti = np.corrcoef(scarto_resa, scarto_prot)[0, 1]
print(f"correlazione grezza {r_grezza:.3f}; a parità di trattamento e blocco {r_scarti:.3f}")

# --- Riferimento frequentista (come lmer(... ~ trattamento + (1 | blocco)) in R) ------------------
for risposta in ("resa_t_ha", "proteina_pct"):
    m = smf.mixedlm(f"{risposta} ~ trattamento", data=dat, groups=dat["blocco"]).fit(reml=True)
    print(f"mixedlm {risposta}: VR - FR = {m.params['trattamento[T.VR]']:.4f}")

# --- Stima con Stan ------------------------------------------------------------------------------
dati_stan = {"N": len(dat), "K": 3, "B": 6,
             "y": dat[["resa_t_ha", "proteina_pct"]].to_numpy(),
             "tratt": dat["trattamento"].cat.codes.to_numpy() + 1,
             "blocco": dat["blocco"].to_numpy(),
             "soglia_resa": -0.20, "soglia_proteina": 0}
mod = modello("41_risposte_correlate")
fit = campiona(mod, dati_stan, adapt_delta=0.95)
diagnostica(fit)
tab = riassunto(fit, ["mu", "sigma", "tau", "rho_res", "delta", "successo"])
print(tab)
print(f"R-hat massimo {tab['rhat'].max():.3f}; ESS bulk minimo {tab['ess_bulk'].min():.0f}")
rho = fit.stan_variable("rho_res")
print(f"rho_res: intervallo 95% [{np.quantile(rho, 0.025):.2f}, {np.quantile(rho, 0.975):.2f}]; "
      f"P(rho < 0) = {np.mean(rho < 0):.3f}")

# --- La probabilità congiunta --------------------------------------------------------------------
d = fit.stan_variable("delta")                      # (draws, 2): VR - FR per resa e proteina
p_resa, p_prot = np.mean(d[:, 0] > -0.20), np.mean(d[:, 1] > 0)
print(pd.Series({"p_resa": p_resa, "p_prot": p_prot, "prodotto": p_resa * p_prot,
                 "congiunta": fit.stan_variable("successo").mean()}).round(4).to_string())
print(f"correlazione tra i due contrasti: {np.corrcoef(d[:, 0], d[:, 1])[0, 1]:.3f}")

# --- Una parcella nuova di VR --------------------------------------------------------------------
yn = fit.stan_variable("y_nuova_VR")
p_r, p_p = np.mean(yn[:, 0] >= 6), np.mean(yn[:, 1] >= 13.5)
print("Parcella nuova VR (resa >= 6 t/ha e proteina >= 13,5%):")
print(pd.Series({"p_resa": p_r, "p_proteina": p_p, "prodotto": p_r * p_p,
                 "congiunta": np.mean((yn[:, 0] >= 6) & (yn[:, 1] >= 13.5))}).round(4).to_string())

# --- Grafico: dati grezzi, scarti, coppie di contrasti -------------------------------------------
fig, axs = nuova_figura(24, 9.5, ncols=3)
ax = axs[0]
for t in ["FR", "VR", "ZR"]:
    s = dat[dat["trattamento"] == t]
    ax.plot(s["resa_t_ha"], s["proteina_pct"], "o", color=COL_TRATT[t], ms=4)
    ax.text(s["resa_t_ha"].mean(), s["proteina_pct"].mean() + 0.35, t, color=COL_TRATT[t],
            fontsize=10, fontweight="bold", ha="center")
ax.set_xlabel("resa (t/ha)")
ax.set_ylabel("proteina (%)")
ax.set_title(f"(a) Dati grezzi: r = {r_grezza:+.2f}".replace(".", ","))
assi_range(ax, dat["resa_t_ha"], dat["proteina_pct"])

ax = axs[1]
ax.axhline(0, color="#cccccc", lw=0.6)
ax.axvline(0, color="#cccccc", lw=0.6)
ax.plot(scarto_resa, scarto_prot, "o", color=COL_DATI, ms=4)
ax.set_xlabel("scarto di resa (t/ha)")
ax.set_ylabel("scarto di proteina (punti %)")
ax.set_title(f"(b) Scarti: r = {r_scarti:.2f}, ρ stimato {rho.mean():.2f}".replace(".", ","))
assi_range(ax, scarto_resa, scarto_prot)

ax = axs[2]
ax.fill_between([-0.20, d[:, 0].max()], 0, d[:, 1].max(), color=COL_ACCENTO, alpha=0.08, lw=0)
ax.plot(d[:, 0], d[:, 1], ".", color=COL_DATI, ms=1.2, alpha=0.3)
ax.axvline(-0.20, color=COL_ACCENTO, lw=0.8, ls="--")
ax.axhline(0, color=COL_ACCENTO, lw=0.8, ls="--")
ax.text(d[:, 0].max(), d[:, 1].max(), "perdita < 0,2 t/ha\ne proteina in aumento",
        color=COL_ACCENTO, fontsize=8, ha="right", va="top")
ax.set_xlabel("Δ resa, VR − FR (t/ha)")
ax.set_ylabel("Δ proteina, VR − FR (punti %)")
ax.set_title(f"(c) VR − FR: P(entrambi) = {fit.stan_variable('successo').mean():.2f}"
             .replace(".", ","))
assi_range(ax, d[:, 0], d[:, 1])
fig.suptitle("La correlazione tra resa e proteina cambia segno quando si tolgono "
             "trattamenti e blocchi", x=0.01, ha="left", fontsize=11)
salva_figura(fig, "cap41")
