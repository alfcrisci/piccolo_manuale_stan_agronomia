"""Capitolo 16 - Controllare il modello (versione CmdStanPy).

Dati:
  - sezione 2: prior predictive check del modello del capitolo 4 (solo simulazione dalle priors);
  - sezioni 3-4: datasets::InsectSprays (esportati da R in dati/python/cap16_insectsprays.csv);
  - sezione 5: dati/16_frumento_multiambiente.csv (simulati a partire da dati di campo di
    M. Napoli, DAGRI, Università di Firenze), validazione per gruppi.
Modelli: stan/13_poisson.stan, stan/13_negbin.stan, stan/16_validazione_gruppi.stan, gli stessi
del capitolo (sezione 5: adapt_delta = 0.999, max_treedepth = 12).
Uso, dalla cartella del progetto:  python python/cap16.py
La sezione 5 rifà 2 + 16 stime (alcuni minuti). Con FARE_CV = False si salta la validazione
incrociata per gruppi (16 rifit).
"""
import numpy as np
import pandas as pd
import arviz as az
import statsmodels.api as sm
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, assi_range, campiona, diagnostica, leggi_csv,
                    modello, nuova_figura, riassunto, salva_figura)

FARE_CV = True      # validazione incrociata per sito e per annata: 16 rifit come nel capitolo

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def confronta(dizionario):
    """Come loo::loo_compare: elpd, differenza dal migliore e errore standard della differenza."""
    righe = {k: (l.elpd, l.se, l.p, np.asarray(l.elpd_i).ravel()) for k, l in dizionario.items()}
    migliore = max(righe, key=lambda k: righe[k][0])
    tab = pd.DataFrame({k: {"elpd": v[0], "se": v[1], "p_loo": v[2],
                            "elpd_diff": v[0] - righe[migliore][0],
                            "se_diff": np.sqrt(len(v[3]) * np.var(v[3] - righe[migliore][3]))}
                        for k, v in righe.items()}).T
    return tab.sort_values("elpd", ascending=False).round(1)


def loo_fit(fit, var="log_lik"):
    """PSIS-LOO con arviz dal vettore log_lik di generated quantities."""
    idata = az.from_cmdstanpy(posterior=fit, log_likelihood=var)
    return az.loo(idata, pointwise=True)


# --- Sezione 2: prior predictive check (modello del capitolo 4) ----------------------------------
rng = np.random.default_rng(1)
S = 100
a = rng.normal(70, 30, S)
b = rng.normal(0, 0.5, S)
x = np.arange(0, 131, 10)
rette = a[:, None] + b[:, None] * (x[None, :] - 65)
print(f"Prior predictive: {np.mean((rette < 0).any(axis=1)):.2f} delle {S} rette scende "
      "sotto zero (q/ha) tra 0 e 130 kg N/ha")

# --- Sezioni 3-4: InsectSprays, Poisson contro binomiale negativa --------------------------------
ins = leggi_csv("cap16_insectsprays.csv")
y = ins["count"].to_numpy()
lista = {"N": len(ins), "J": 6, "g": ins["g"].to_numpy(), "y": y}

# Riferimento frequentista: glm di Poisson e binomiale negativa (AIC)
glm_p = smf.glm("count ~ spray", data=ins, family=sm.families.Poisson()).fit()
nb = smf.negativebinomial("count ~ spray", data=ins).fit(disp=0)
print(f"AIC Poisson {glm_p.aic:.1f}   AIC binomiale negativa {nb.aic:.1f}")
print(f"Dispersione di Pearson (Poisson): {glm_p.pearson_chi2 / glm_p.df_resid:.2f}")

fit_p = campiona(modello("13_poisson"), lista)
fit_nb = campiona(modello("13_negbin"), lista)
diagnostica(fit_p)
diagnostica(fit_nb)
loo_p, loo_nb = loo_fit(fit_p), loo_fit(fit_nb)
print(confronta({"poisson": loo_p, "negbin": loo_nb}))
for nome, l in (("Poisson", loo_p), ("binomiale negativa", loo_nb)):
    k = np.asarray(l.pareto_k).ravel()
    print(f"{nome}: Pareto k massimo {k.max():.2f}; sopra 0,7: {np.sum(k > 0.7)}")

# --- Sezione 5: validazione per gruppi -----------------------------------------------------------
dat = leggi_csv("16_frumento_multiambiente.csv")
dat["tratt"] = dat["trattamento"].map({"FR": 1, "VR": 2, "ZR": 3})
dat["id_anno"] = dat["anno"] - 2020
stima = dat[dat["insieme"] == "addestramento"].reset_index(drop=True)
verifica = dat[dat["insieme"] != "addestramento"].reset_index(drop=True)
print(f"Stima: {len(stima)} parcelle; verifica: "
      + ", ".join(f"{k} {v}" for k, v in verifica["insieme"].value_counts().sort_index().items()))
m16 = modello("16_validazione_gruppi")


def prepara(st, ve, con_cov):
    cs, ca = st["indice_suolo"].mean(), st["indice_idrico"].mean()   # centri dalla sola stima
    return {"N": len(st), "S": 5, "A": 5, "tratt": st["tratt"].to_numpy(),
            "sito": st["sito"].to_numpy(), "anno": st["id_anno"].to_numpy(),
            "suolo": (st["indice_suolo"] - cs).to_numpy(),
            "acqua": (st["indice_idrico"] - ca).to_numpy(), "y": st["resa_t_ha"].to_numpy(),
            "con_cov": con_cov, "N_t": len(ve), "tratt_t": ve["tratt"].to_numpy(),
            "sito_t": ve["sito"].to_numpy(), "anno_t": ve["id_anno"].to_numpy(),
            "suolo_t": (ve["indice_suolo"] - cs).to_numpy(),
            "acqua_t": (ve["indice_idrico"] - ca).to_numpy(), "y_t": ve["resa_t_ha"].to_numpy()}


def adatta(st, ve, con_cov):
    return campiona(m16, prepara(st, ve, con_cov), adapt_delta=0.999, max_treedepth=12)


def crps(draws, yv):
    """CRPS da campioni: E|Y - y| - 1/2 E|Y - Y'| (formula con i campioni ordinati)."""
    s = np.sort(draws)
    m = len(s)
    e_yy = 2 * np.sum(s * (2 * np.arange(1, m + 1) - m - 1)) / m ** 2
    return np.mean(np.abs(s - yv)) - 0.5 * e_yy


def valuta(fit, ve):
    """Una riga per parcella esclusa: previsione, intervallo 95%, PIT, elpd, CRPS."""
    yr = fit.stan_variable("y_rep_t")
    ll = fit.stan_variable("log_lik_t")
    yv = ve["resa_t_ha"].to_numpy()
    mx = ll.max(axis=0)
    return pd.DataFrame({"y": yv, "pred": yr.mean(0),
                         "lo": np.quantile(yr, 0.025, axis=0),
                         "hi": np.quantile(yr, 0.975, axis=0),
                         "pit": (yr <= yv).mean(0),
                         "elpd": mx + np.log(np.mean(np.exp(ll - mx), axis=0)),
                         "crps": [crps(yr[:, i], yv[i]) for i in range(len(yv))]})


def riassumi(v):
    return pd.Series({"n": len(v), "MAE": np.mean(np.abs(v["pred"] - v["y"])),
                      "distorsione": np.mean(v["pred"] - v["y"]),
                      "copertura95": np.mean((v["y"] >= v["lo"]) & (v["y"] <= v["hi"])),
                      "elpd": v["elpd"].sum(), "CRPS": v["crps"].mean()}).round(3)


fit0, fit1 = adatta(stima, verifica, 0), adatta(stima, verifica, 1)
for nome, f in (("M0", fit0), ("M1", fit1)):
    print(nome, end=": ")
    diagnostica(f)
s1 = fit1.summary()
print(f"M1: R-hat massimo {s1['R_hat'].max():.3f}, ESS bulk minimo {s1['ESS_bulk'].min():.0f}")
l0, l1 = loo_fit(fit0), loo_fit(fit1)
print("LOO puntuale sulle 192 parcelle di stima:")
print(confronta({"M0": l0, "M1": l1}))
print(f"Pareto k massimo: M0 {np.max(l0.pareto_k):.2f}, M1 {np.max(l1.pareto_k):.2f}")
est = pd.concat([valuta(fit0, verifica).assign(modello="M0", insieme=verifica["insieme"]),
                 valuta(fit1, verifica).assign(modello="M1", insieme=verifica["insieme"])])
print("Parcelle escluse (sito 5, annata 2025, sito 5 nel 2025):")
print(est.groupby(["insieme", "modello"]).apply(riassumi, include_groups=False))

cv = pd.DataFrame()
if FARE_CV:
    # kfold_split_grouped(K = 4) con 4 siti (o 4 annate) mette un gruppo per piega: si toglie a
    # turno ciascun gruppo; l'ordine delle pieghe non cambia i risultati.
    divergenze = 0
    for gruppo in ("sito", "anno"):
        for g in sorted(stima[gruppo].unique()):
            dentro, fuori = stima[stima[gruppo] != g], stima[stima[gruppo] == g]
            for cc in (0, 1):
                f = adatta(dentro, fuori, cc)
                divergenze += int(np.sum(f.divergences))
                cv = pd.concat([cv, valuta(f, fuori).assign(schema=gruppo, modello=f"M{cc}")])
    print(f"Divergenze nei 16 rifit: {divergenze}")
    print("Validazione incrociata per gruppi (togli un sito / togli un'annata):")
    print(cv.groupby(["schema", "modello"]).apply(riassumi, include_groups=False))

# --- Grafico: controllo predittivo della binomiale negativa (ECDF dei dati e di 50 repliche) -----
yrep = fit_nb.stan_variable("y_rep")
griglia = np.arange(0, max(y.max(), yrep[:50].max()) + 1)
fig, ax = nuova_figura()
for r in yrep[:50]:
    ax.step(griglia, [(r <= v).mean() for v in griglia], where="post", color="#bbbbbb", lw=0.5)
ecdf_oss = np.array([(y <= v).mean() for v in griglia])
ax.step(griglia, ecdf_oss, where="post", color=COL_DATI, lw=1.6)
ax.text(8.5, ecdf_oss[8] - 0.04, "dati osservati", color=COL_DATI, fontsize=9, va="top")
ax.text(30, 0.8, "in grigio: 50 dataset simulati\ndalla binomiale negativa", color="#888888",
        fontsize=8.5, va="top")
diff = loo_nb.elpd - loo_p.elpd
ax.text(30, 0.45, f"LOO: elpd binomiale negativa\n− elpd Poisson = {diff:.1f}".replace(".", ","),
        color=COL_ACCENTO, fontsize=8.5, va="top")
ax.set_xlabel("insetti per parcella")
ax.set_ylabel("quota di parcelle con al massimo x insetti")
ax.set_title("InsectSprays: i dati osservati stanno dentro le simulazioni")
assi_range(ax, griglia, [0, 1])
salva_figura(fig, "cap16")

# --- Secondo grafico: errore assoluto medio di M0 e M1 per unità esclusa -------------------------
nomi = {"nuova_annata": "nuova annata 2025", "nuovo_sito": "nuovo sito 5",
        "nuovo_sito_annata": "sito 5 nel 2025"}
mae = est.assign(unita=est["insieme"].map(nomi), err=np.abs(est["pred"] - est["y"]))
if FARE_CV:
    mae = pd.concat([mae, cv.assign(unita=cv["schema"].map({"sito": "togli un sito (CV)",
                                                             "anno": "togli un'annata (CV)"}),
                                    err=np.abs(cv["pred"] - cv["y"]))])
tab = mae.groupby(["unita", "modello"])["err"].mean().unstack()
ordine = [u for u in ["togli un'annata (CV)", "togli un sito (CV)", "nuova annata 2025",
                      "nuovo sito 5", "sito 5 nel 2025"] if u in tab.index][::-1]
tab = tab.loc[ordine]
print(tab.round(3))
fig, ax = nuova_figura(16, 8)
for i, (u, r) in enumerate(tab.iterrows()):
    ax.plot([r["M0"], r["M1"]], [i, i], color="#cccccc", lw=0.8)
    ax.plot(r["M0"], i, "o", color=COL_DATI, ms=5)
    ax.plot(r["M1"], i, "o", color=COL_ACCENTO, ms=5)
    ax.text(r["M0"], i + 0.18, "M0", color=COL_DATI, fontsize=8, ha="center")
    ax.text(r["M1"], i + 0.18, "M1", color=COL_ACCENTO, fontsize=8, ha="center")
ax.set_yticks(range(len(tab)), tab.index)
ax.set_xlabel("errore assoluto medio (t/ha)")
ax.set_ylim(-0.5, len(tab) - 0.3)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_bounds(tab.min().min(), tab.max().max())
ax.set_title("M1 meglio per le annate nuove, peggio sul sito 5 fuori campo")
salva_figura(fig, "cap16_validazione")
