"""Capitolo 45 - Mappare il suolo: processo gaussiano e validazione a blocchi (versione CmdStanPy).

Dati simulati: dati/45_suolo_campioni.csv (SOC in 65 celle campionate) e dati/45_griglia.csv
(le 100 celle del campo, con il SOC vero usato solo per il controllo), gli stessi del capitolo.
Modello: stan/45_kriging_suolo.stan, lo stesso del capitolo (forma marginale, kernel esponenziale).
Le predizioni nelle celle non campionate si calcolano qui con numpy, draw per draw.
Uso, dalla cartella del progetto:  python python/cap45.py

GPU: con molti punti la fattorizzazione di Cholesky domina il tempo di calcolo; con una scheda
OpenCL installata si compila con  modello("45_kriging_suolo", cpp_options={"STAN_OPENCL": True})
e si campiona con  campiona(mod, dati, opencl_ids=[0, 0])  (non usato qui: con 65 punti la CPU
basta; vedi l'appendice "Da R a Python").
"""
import numpy as np
import pandas as pd
from scipy import optimize
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist, pdist

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
campioni = leggi_csv("45_suolo_campioni.csv")        # 65 celle campionate
griglia = leggi_csv("45_griglia.csv")                # tutte le 100 celle
print(campioni["soc_g_kg"].describe().round(2))
xy = campioni[["x_m", "y_m"]].to_numpy(dtype=float)
y = campioni["soc_g_kg"].to_numpy()
print("distanze tra campioni (m):", np.round([pdist(xy).min(), pdist(xy).max()], 1))

# --- Riferimento frequentista (come gls(..., corExp(nugget = TRUE), method = "ML") di nlme) -------
D = cdist(xy, xy)


def ml_negativa(par):
    """Verosimiglianza profilata: mu e varianza totale in forma chiusa, (range, pepita) liberi."""
    rng_, pep = np.exp(par[0]), 1 / (1 + np.exp(-par[1]))
    R = (1 - pep) * np.exp(-D / rng_)
    np.fill_diagonal(R, 1.0)
    c = cho_factor(R)
    uno = np.ones(len(y))
    mu = (uno @ cho_solve(c, y)) / (uno @ cho_solve(c, uno))
    r = y - mu
    s2 = r @ cho_solve(c, r) / len(y)
    logdet = 2 * np.sum(np.log(np.diag(c[0])))
    return 0.5 * (len(y) * np.log(2 * np.pi * s2) + logdet + len(y)), mu, s2


ott = optimize.minimize(lambda p: ml_negativa(p)[0], x0=[np.log(300), -2], method="Nelder-Mead")
_, mu_ml, s2_ml = ml_negativa(ott.x)
print(f"ML: range (= rho) {np.exp(ott.x[0]):.1f} m; pepita {1 / (1 + np.exp(-ott.x[1])):.4f}; "
      f"mu {mu_ml:.3f}; sd totale {np.sqrt(s2_ml):.3f}")

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("45_kriging_suolo")
fit = campiona(mod, {"N": len(y), "coord": xy, "y": y})
diagnostica(fit)
tab = riassunto(fit, ["mu", "eta", "rho", "sigma", "eta2_su_rho"])
print(tab)
print(f"R-hat massimo {tab['rhat'].max():.3f}; ESS minimo {tab['ess_bulk'].min():.0f} (bulk), "
      f"{tab['ess_tail'].min():.0f} (coda)")


# --- Predire dove non abbiamo campionato ---------------------------------------------------------
def predici_gp(fit, oss, nuovi, n_draw=1000, rumore=False, seme=123):
    """Per ogni draw di (mu, eta, rho, sigma): media e varianza del kriging, poi un valore estratto."""
    rng = np.random.default_rng(seme)
    dr = np.column_stack([fit.stan_variable(v) for v in ("mu", "eta", "rho", "sigma")])
    dr = dr[np.round(np.linspace(0, len(dr) - 1, n_draw)).astype(int)]
    xo = oss[["x_m", "y_m"]].to_numpy(dtype=float)
    xn = nuovi[["x_m", "y_m"]].to_numpy(dtype=float)
    D_oo, D_no = cdist(xo, xo), cdist(xn, xo)
    yo = oss["soc_g_kg"].to_numpy()
    sim = np.empty((n_draw, len(xn)))
    for s, (mu, eta, rho, sig) in enumerate(dr):
        L = np.linalg.cholesky(eta**2 * np.exp(-D_oo / rho) + sig**2 * np.eye(len(xo)))
        A = solve_triangular(L, (eta**2 * np.exp(-D_no / rho)).T, lower=True)
        b = solve_triangular(L, yo - mu, lower=True)
        media = mu + A.T @ b                                   # media condizionale
        varianza = eta**2 - np.sum(A**2, axis=0) + (sig**2 if rumore else 0)
        sim[s] = rng.normal(media, np.sqrt(np.maximum(varianza, 1e-10)))
    return sim


soc = predici_gp(fit, campioni, griglia)               # SOC vero (latente) nelle 100 celle
griglia["mediana"] = np.median(soc, axis=0)
griglia["ampiezza"] = np.quantile(soc, 0.975, axis=0) - np.quantile(soc, 0.025, axis=0)
griglia["p_sotto15"] = np.mean(soc < 15, axis=0)
print("ampiezza media dell'intervallo al 95% (0 = non campionata, 1 = campionata):")
print(griglia.groupby("campionata")["ampiezza"].mean().round(3).to_string())
print(f"celle con P(SOC < 15) > 0,8: {np.sum(griglia['p_sotto15'] > 0.8)}; "
      f"> 0,5: {np.sum(griglia['p_sotto15'] > 0.5)}")
print(pd.crosstab(griglia["soc_vero_g_kg"] < 15, griglia["p_sotto15"] > 0.5,
                  rownames=["vero_sotto15"], colnames=["p_oltre_05"]))   # solo con dati simulati

# --- Validazione a blocchi spaziali: si esclude la fascia x > 350 m -------------------------------
prova = campioni["x_m"] > 350
stima, verifica = campioni[~prova], campioni[prova]
fit_b = campiona(mod, {"N": len(stima), "coord": stima[["x_m", "y_m"]].to_numpy(dtype=float),
                       "y": stima["soc_g_kg"].to_numpy()})
diagnostica(fit_b)
nuove = predici_gp(fit_b, stima, verifica, rumore=True)  # nuove misure, non SOC latente
inf, sup = np.quantile(nuove, 0.025, axis=0), np.quantile(nuove, 0.975, axis=0)
v = verifica["soc_g_kg"].to_numpy()
print(pd.Series({"n_stima": len(stima), "n_verifica": len(verifica),
                 "RMSE": np.sqrt(np.mean((np.median(nuove, axis=0) - v) ** 2)),
                 "RMSE_media": np.sqrt(np.mean((stima["soc_g_kg"].mean() - v) ** 2)),
                 "copertura95": np.mean((v >= inf) & (v <= sup)),
                 "ampiezza95": np.mean(sup - inf)}).round(4).to_string())

# --- Grafico: mediana, ampiezza dell'intervallo, probabilità di SOC < 15 --------------------------
fig, axs = nuova_figura(24, 7.5, ncols=3)
xs, ys = np.sort(griglia["x_m"].unique()), np.sort(griglia["y_m"].unique())
estensione = [xs[0] - 25, xs[-1] + 25, ys[0] - 20, ys[-1] + 20]
pannelli = [("mediana", "SOC, mediana (g/kg)", "YlOrBr"),
            ("ampiezza", "ampiezza intervallo 95% (g/kg)", "Greys"),
            ("p_sotto15", "P(SOC < 15 g/kg)", "Reds")]
for ax, (col, titolo, cmap) in zip(axs, pannelli):
    Z = griglia.pivot(index="y_m", columns="x_m", values=col).to_numpy()
    im = ax.imshow(Z, origin="lower", extent=estensione, cmap=cmap, aspect="equal",
                   vmin=0 if col == "p_sotto15" else None, vmax=1 if col == "p_sotto15" else None)
    ax.plot(campioni["x_m"], campioni["y_m"], ".", color=COL_DATI, ms=2.5)
    if col == "p_sotto15":
        alte = griglia[griglia["p_sotto15"] > 0.8]
        ax.plot(alte["x_m"], alte["y_m"], "s", mfc="none", mec="black", ms=9, mew=0.8)
    fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    ax.set_title(titolo, fontsize=9.5)
    ax.set_xlabel("x (m)")
    for lato in ("left", "bottom"):
        ax.spines[lato].set_visible(False)
axs[0].set_ylabel("y (m)")
fig.suptitle(f"In {np.sum(griglia['p_sotto15'] > 0.8)} celle il SOC è quasi certamente sotto "
             "15 g/kg (quadrati: P > 0,8); punti: celle campionate", x=0.01, ha="left",
             fontsize=11)
salva_figura(fig, "cap45")
