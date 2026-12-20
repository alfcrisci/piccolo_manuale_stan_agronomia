"""Capitolo 47 - Dose variabile e valore dell'informazione (versione CmdStanPy).

Dati simulati: dati/47_prove_dose.csv (4 zone x 6 dosi di azoto x 4 blocchi), più
dati/45_suolo_campioni.csv e dati/45_griglia.csv per l'EVSI, gli stessi file del capitolo.
Modelli: stan/47_dose_variabile.stan (curve quadratiche gerarchiche per zona) e
stan/45_kriging_suolo.stan (processo gaussiano del capitolo 45), gli stessi del capitolo.
Uso, dalla cartella del progetto:  python python/cap47.py
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
prove = leggi_csv("47_prove_dose.csv")
print(prove.pivot_table(index="zona", columns="n_kg_ha", values="resa_t_ha", aggfunc="mean")
      .round(2))

# --- Riferimento frequentista: il capitolo non ne ha uno (vedi "Bayesiano e frequentista") -------
print("Riferimento frequentista: il capitolo non ne riporta uno (regressione quadratica per zona "
      "con dose economica per sostituzione).")

# --- Stima con Stan: curve di risposta per zona --------------------------------------------------
fit = campiona(modello("47_dose_variabile"),
               {"N": len(prove), "Z": 4, "B": 4, "zona": prove["zona"].to_numpy(),
                "blocco": prove["blocco"].to_numpy(), "n100": prove["n_kg_ha"].to_numpy() / 100,
                "y": prove["resa_t_ha"].to_numpy()}, adapt_delta=0.99)
diagnostica(fit)
tab = riassunto(fit, ["a", "b", "g", "tau_a", "tau_b", "tau_g", "sigma", "n_max_resa"])
print(tab)
print(f"R-hat massimo {tab['rhat'].max():.3f}; ESS minimo {tab['ess_bulk'].min():.0f} (bulk), "
      f"{tab['ess_tail'].min():.0f} (coda)")

# --- Dalla posteriori alla dose ------------------------------------------------------------------
P, CN = 260, 1.20
dosi = np.arange(0, 201, 10)
a, b, g = (fit.stan_variable(v) for v in ("a", "b", "g"))     # (draws, 4)
n = dosi / 100
margine = P * (a[:, :, None] + b[:, :, None] * n - g[:, :, None] * n**2) - CN * dosi  # draw x zona x dose
atteso = margine.mean(axis=0)                                  # zona x dose
dose_vr = dosi[atteso.argmax(axis=1)]                          # dose VR per zona
dose_unif = dosi[atteso.mean(axis=0).argmax()]                 # migliore dose uniforme
print("dose VR per zona:", dose_vr, "; migliore dose uniforme:", dose_unif)

# --- Il guadagno della dose variabile, draw per draw ---------------------------------------------
j = {d: i for i, d in enumerate(dosi)}
guadagno = np.mean([margine[:, z, j[dose_vr[z]]] - margine[:, z, j[dose_unif]] for z in range(4)],
                   axis=0)
q = np.quantile(guadagno, [0.05, 0.5, 0.95])
print(pd.Series({"media": guadagno.mean(), "5%": q[0], "50%": q[1], "95%": q[2],
                 "P_positivo": np.mean(guadagno > 0),
                 "P_oltre_23": np.mean(guadagno > 23)}).round(4).to_string())
fr = np.mean([margine[:, z, j[180]] - margine[:, z, j[dose_unif]] for z in range(4)], axis=0)
print(f"FR (180 kg/ha) - migliore uniforme: {fr.mean():.2f} EUR/ha; P(FR peggio) = "
      f"{np.mean(fr < 0):.3f}")

# --- Il valore dell'informazione campionaria (EVSI) ----------------------------------------------
campioni = leggi_csv("45_suolo_campioni.csv")
griglia = leggi_csv("45_griglia.csv")
xo = campioni[["x_m", "y_m"]].to_numpy(dtype=float)
xg = griglia[["x_m", "y_m"]].to_numpy(dtype=float)
yo = campioni["soc_g_kg"].to_numpy()
fit_gp = campiona(modello("45_kriging_suolo"), {"N": len(yo), "coord": xo, "y": yo})
diagnostica(fit_gp)
th = {v: fit_gp.stan_variable(v).mean() for v in ("mu", "eta", "rho", "sigma")}   # plug-in


def cov_exp(D):
    return th["eta"] ** 2 * np.exp(-D / th["rho"])


K_oo = cov_exp(cdist(xo, xo)) + th["sigma"] ** 2 * np.eye(len(xo))
K_go = cov_exp(cdist(xg, xo))
m0 = th["mu"] + K_go @ np.linalg.solve(K_oo, yo - th["mu"])   # media del SOC latente oggi
C0 = cov_exp(cdist(xg, xg)) - K_go @ np.linalg.solve(K_oo, K_go.T)   # sua covarianza

# decisione per cella (0,2 ha): correggere (48 EUR/ha) o no (175 EUR/ha di perdita se SOC < 15)
area, costo_corr, perdita, costo_campione = 0.2, 48, 175, 4.5


def perdita_attesa(m, s):
    """m, s: medie e sd delle celle; con m a due dimensioni (esiti x celle) somma per riga."""
    return np.sum(np.minimum(costo_corr * area, perdita * area * stats.norm.cdf((15 - m) / s)),
                  axis=-1)


sd0 = np.sqrt(np.diag(C0))
base = perdita_attesa(m0, sd0)                                # EUR sul campo, decidendo oggi
nodi = stats.norm.ppf((np.arange(1, 400) - 0.5) / 399)        # possibili esiti del nuovo campione


def evsi(j):
    v_y = C0[j, j] + th["sigma"] ** 2                         # varianza predittiva della misura
    s_dopo = np.sqrt(np.maximum(np.diag(C0) - C0[:, j] ** 2 / v_y, 1e-10))
    y_new = m0[j] + np.sqrt(v_y) * nodi
    m_dopo = m0[None, :] + np.outer(y_new - m0[j], C0[:, j] / v_y)
    return base - perdita_attesa(m_dopo, s_dopo).mean()       # EVSI lordo, EUR


candidate = np.flatnonzero(griglia["campionata"].to_numpy() == 0)
griglia["evsi_lordo"] = np.nan
griglia.loc[candidate, "evsi_lordo"] = [evsi(c) for c in candidate]
migliore = candidate[np.argmax(griglia.loc[candidate, "evsi_lordo"])]
print(pd.Series({"perdita_oggi": base, "cella": griglia.loc[migliore, "cella"],
                 "EVSI_lordo": griglia.loc[migliore, "evsi_lordo"],
                 "EVSI_netto": griglia.loc[migliore, "evsi_lordo"] - costo_campione})
      .round(4).to_string())
griglia["p0"] = stats.norm.cdf((15 - m0) / sd0)               # P(SOC < 15) decidendo oggi
print(griglia.sort_values("evsi_lordo", ascending=False)[["cella", "p0", "evsi_lordo"]].head(6)
      .round(4).to_string(index=False))
ev = griglia.loc[candidate, "evsi_lordo"].to_numpy()
print(f"mediana EVSI lordo {np.median(ev):.4f}; correlazione con la sd della cella "
      f"{np.corrcoef(ev, sd0[candidate])[0, 1]:.3f}; celle con EVSI netto > 0: "
      f"{np.sum(ev - costo_campione > 0)} su {len(candidate)}")

# --- Grafico: guadagno della VR (sinistra), EVSI netto (destra) ----------------------------------
fig, (ax, ax2) = nuova_figura(24, 9, ncols=2, gridspec_kw={"width_ratios": [1.2, 1]})
ax.hist(guadagno, bins=50, color="#8c8c8c")
ax.axvline(0, color=COL_DATI, lw=0.6)
ax.axvline(23, color=COL_ACCENTO, lw=1, ls="--")
alto = ax.get_ylim()[1]
ax.text(23, alto * 0.9, "costo operativo\nin più della VR\n(23 €/ha) ", color=COL_ACCENTO,
        fontsize=8, ha="right", va="top")
ax.text(4, alto * 0.5, f"media {guadagno.mean():.2f} €/ha\n"
        f"P(> 0) = {np.mean(guadagno > 0):.2f}".replace(".", ","), fontsize=8, color=COL_DATI,
        ha="left")
ax.set_xlim(guadagno.min() - 1, 25)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("guadagno VR − migliore dose uniforme (€/ha, per draw)")
ax.set_title("La VR guadagna meno di 2 €/ha: non copre i 23 €/ha in più")

netto = griglia["evsi_lordo"] - costo_campione
xs, ys = np.sort(griglia["x_m"].unique()), np.sort(griglia["y_m"].unique())
Z = griglia.assign(n=netto).pivot(index="y_m", columns="x_m", values="n").to_numpy()
im = ax2.imshow(Z, origin="lower", cmap="Reds_r", vmin=np.nanmin(Z), vmax=0, aspect="equal",
                extent=[xs[0] - 25, xs[-1] + 25, ys[0] - 20, ys[-1] + 20])
ax2.plot(campioni["x_m"], campioni["y_m"], ".", color="#bbbbbb", ms=2.5)
cm = griglia.loc[migliore]
ax2.plot(cm["x_m"], cm["y_m"], "s", mfc="none", mec="black", ms=9)
ax2.text(cm["x_m"], cm["y_m"] + 30, f"migliore: {netto[migliore]:.2f} €".replace(".", ","),
         fontsize=8, ha="center")
fig.colorbar(im, ax=ax2, shrink=0.8, pad=0.02, label="EVSI netto (€), sempre < 0")
ax2.set_xlabel("x (m)")
ax2.set_ylabel("y (m)")
for lato in ("left", "bottom"):
    ax2.spines[lato].set_visible(False)
ax2.set_title("Nessun nuovo campione vale il suo costo")
salva_figura(fig, "cap47")
