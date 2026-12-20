"""Capitolo 40 - Numerosità campionaria per simulazione (versione CmdStanPy).

Dati: nessun dato osservato. I valori di progetto (sigma = 0,31 t/ha, differenza 0,3 t/ha) vengono
dal capitolo 35 (agridat::john.alpha); gli esperimenti sono simulati qui con numpy.
Modello: stan/06_anova_una_via.stan con J = 2, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap40.py

Il capitolo stima in R circa 1000 modelli Stan (40 minuti). Qui le ripetizioni sono le stesse del
capitolo (costanti N_SIM_*, riducibili per una prova veloce); con 6 fit in parallelo lo script dura
circa 3 minuti. I dati simulati
non sono gli stessi di R (generatore diverso): i risultati coincidono entro l'errore Monte Carlo.
Le repliche girano in parallelo (N_PROCESSI fit alla volta, 2 catene ciascuno), come suggerisce il
paragrafo "Il costo del calcolo".
"""
import time
from concurrent.futures import ThreadPoolExecutor

import cmdstanpy
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import TTestIndPower

from comune import COL_ACCENTO, COL_DATI, assi_range, modello, nuova_figura, salva_figura

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
cmdstanpy.disable_logging()            # centinaia di fit: niente messaggi per ogni catena

N_SIM_POTENZA = 100    # come nel capitolo (100 per numerosità); ridurre (es. 20) per una prova veloce
N_SIM_COPERTURA = 200  # come nel capitolo
N_SIM_SBC = 200        # come nel capitolo
N_SIM_T = 20000        # scorciatoia t: come nel capitolo (è veloce)
N_PROCESSI = 6         # fit Stan in parallelo

rng = np.random.default_rng(123)
sigma, delta = 0.31, 0.3

# --- Dati: nessuno, si simulano gli esperimenti ---------------------------------------------------
mod = modello("06_anova_una_via")       # compilato una volta sola, fuori dal ciclo


def stima(y, r, seme):
    """Un esperimento con r parcelle per varietà: 2 catene brevi, come nel capitolo."""
    dati = {"N": 2 * r, "J": 2, "g": [1] * r + [2] * r, "y": y}
    return mod.sample(data=dati, chains=2, parallel_chains=2, iter_warmup=500,
                      iter_sampling=1000, seed=int(seme), show_progress=False)


def in_parallelo(funzione, argomenti):
    with ThreadPoolExecutor(max_workers=N_PROCESSI) as ex:
        return list(ex.map(lambda a: funzione(*a), argomenti))


# --- Il ciclo di simulazione con Stan: frequenza di successo (potenza) ----------------------------
def successo(r, seme):
    g = np.random.default_rng(seme)
    y = np.concatenate([g.normal(4, sigma, r), g.normal(4 + delta, sigma, r)])
    fit = stima(y, r, seme)
    return np.mean(fit.stan_variable("diff_vs_testimone") > 0) > 0.95


R_STAN = [3, 4, 6, 8, 10, 12]
t0 = time.time()
argomenti = [(r, rng.integers(1, 2**31 - 1)) for r in R_STAN for _ in range(N_SIM_POTENZA)]
esiti = np.array(in_parallelo(successo, argomenti)).reshape(len(R_STAN), N_SIM_POTENZA)
tab_stan = pd.DataFrame({"repliche": R_STAN, "potenza_Stan": esiti.mean(axis=1)})
print(f"Potenza con Stan nel ciclo ({N_SIM_POTENZA} esperimenti per numerosità, "
      f"{len(argomenti)} fit, {time.time() - t0:.0f} s):")
print(tab_stan.to_string(index=False))
print(f"errore Monte Carlo con p = 0,5: {np.sqrt(0.25 / N_SIM_POTENZA):.3f}")


# --- Una scorciatoia: la posteriori della differenza è una t di Student ---------------------------
def successo_t(r, delta_v, sigma_v, g):
    """Vettoriale: delta_v e sigma_v sono vettori lunghi quanto il numero di esperimenti."""
    n = len(delta_v)
    a = g.normal(0, 1, (n, r)) * sigma_v[:, None]
    b = delta_v[:, None] + g.normal(0, 1, (n, r)) * sigma_v[:, None]
    se = np.sqrt((a.var(axis=1, ddof=1) + b.var(axis=1, ddof=1)) / 2) * np.sqrt(2 / r)
    return stats.t.cdf((b.mean(axis=1) - a.mean(axis=1)) / se, df=2 * r - 2) > 0.95


print("Scorciatoia t, potenza:",
      np.round([successo_t(r, np.full(N_SIM_T, delta), np.full(N_SIM_T, sigma), rng).mean()
                for r in R_STAN], 4))

# --- Potenza o assurance? ------------------------------------------------------------------------
R = [3, 4, 6, 8, 10, 12, 16, 20, 30]
potenza = [successo_t(r, np.full(N_SIM_T, 0.3), np.full(N_SIM_T, 0.31), rng).mean() for r in R]
assurance = [successo_t(r, rng.normal(0.3, 0.15, N_SIM_T),
                        rng.lognormal(np.log(0.31), 0.2, N_SIM_T), rng).mean() for r in R]
# come power.t.test(..., alternative = "one.sided"): t non centrale, due gruppi uguali
t_unilaterale = [TTestIndPower().power(effect_size=0.3 / 0.31, nobs1=r, alpha=0.05, ratio=1,
                                       alternative="larger") for r in R]
tab_pa = pd.DataFrame({"parcelle": R, "potenza": potenza, "t_unilaterale": t_unilaterale,
                       "assurance": assurance}).round(3)
print(tab_pa.to_string(index=False))


# --- Copertura e SBC, con Stan nel ciclo ---------------------------------------------------------
def replica(r, mu, sig, seme):
    g = np.random.default_rng(seme)
    y = np.concatenate([g.normal(mu[0], sig, r), g.normal(mu[1], sig, r)])
    try:
        fit = stima(y, r, seme)
    except Exception:                                  # registra i fit falliti
        return dict(ok=0, diverg=np.nan, copre=np.nan, rango_diff=np.nan, rango_sigma=np.nan)
    dd = fit.stan_variable("diff_vs_testimone").ravel()
    sg = fit.stan_variable("sigma")
    vero = mu[1] - mu[0]
    tieni = np.arange(9, 2000, 10)                     # 200 draws diradati (seq(10, 2000, 10) in R)
    q = np.quantile(dd, [0.025, 0.975])
    return dict(ok=1, diverg=int(np.sum(fit.divergences)), copre=float(q[0] < vero < q[1]),
                rango_diff=int(np.sum(dd[tieni] < vero)), rango_sigma=int(np.sum(sg[tieni] < sig)))


t0 = time.time()
cop = pd.DataFrame(in_parallelo(replica, [(6, (4, 4.3), 0.31, rng.integers(1, 2**31 - 1))
                                          for _ in range(N_SIM_COPERTURA)]))
secondi = time.time() - t0
print(pd.Series({"riuscite": cop["ok"].sum(), "divergenze": cop["diverg"].sum(),
                 "copertura": cop["copre"].mean(),
                 "errore_MC": np.sqrt(0.95 * 0.05 / N_SIM_COPERTURA),
                 "secondi": round(secondi, 1)}).to_string())

argomenti = []
for _ in range(N_SIM_SBC):
    mu = rng.normal(30, 20, 2)                         # le priors del modello
    sig = rng.exponential(1 / 0.2)
    argomenti.append((6, tuple(mu), sig, rng.integers(1, 2**31 - 1)))
sbc = pd.DataFrame(in_parallelo(replica, argomenti))
print(pd.Series({"riuscite": sbc["ok"].sum(), "divergenze": sbc["diverg"].sum()}).to_string())
bordi = np.linspace(-0.5, 200.5, 11)
classi = {v: np.histogram(sbc[f"rango_{v}"].dropna(), bins=bordi)[0] for v in ("diff", "sigma")}
print(pd.DataFrame(classi, index=[f"({bordi[i]:.1f},{bordi[i + 1]:.1f}]" for i in range(10)]).T)
p_chi2 = {v: stats.chisquare(c).pvalue for v, c in classi.items()}
print({f"chi2_{v}": round(float(p), 3) for v, p in p_chi2.items()})

# --- Grafico: potenza e assurance (sopra), ranghi SBC (sotto) ------------------------------------
fig, axs = nuova_figura(16, 16, nrows=2)
ax = axs[0]
ax.plot(R, potenza, "-o", color=COL_DATI, ms=3, lw=1.2)
ax.plot(R, assurance, "-o", color=COL_ACCENTO, ms=3, lw=1.2)
ax.text(R[-1] + 0.5, potenza[-1] - 0.03, "potenza (Δ = 0,3 fissato)", color=COL_DATI, fontsize=8.5,
        va="top")
ax.text(R[-1] + 0.5, assurance[-1], "assurance (Δ e σ incerti)", color=COL_ACCENTO, fontsize=8.5,
        va="center")
ax.plot(R_STAN, tab_stan["potenza_Stan"], "x", color=COL_DATI, ms=5)
ax.text(12.5, tab_stan["potenza_Stan"].iloc[-1] - 0.08,
        f"x: Stan nel ciclo ({N_SIM_POTENZA} esperimenti)", color=COL_DATI, fontsize=8)
p_disegno = 1 - stats.norm.cdf(0, 0.3, 0.15)
ax.axhline(p_disegno, color="#aaaaaa", lw=0.6, ls="--")
ax.text(3, p_disegno + 0.02, f"P(Δ > 0) nella prior di disegno = {p_disegno:.2f}".replace(".", ","),
        color="#888888", fontsize=8)
ax.set_xticks([4, 8, 12, 20, 30])
ax.set_xlabel("parcelle per varietà")
ax.set_ylabel("P(successo: P(Δ > 0 | dati) > 0,95)")
ax.set_xlim(2, 43)
ax.set_ylim(0, 1.05)
ax.set_title(f"Con 30 parcelle la potenza è {potenza[-1]:.2f}, l'assurance solo "
             f"{assurance[-1]:.2f}".replace(".", ","))
assi_range(ax, [3, 30], [0, 1])

ax = axs[1]
larg = bordi[1] - bordi[0]
centri = (bordi[:-1] + bordi[1:]) / 2
ax.bar(centri, classi["diff"], width=larg * 0.92, color="#8c8c8c")
ax.bar(centri + 240, classi["sigma"], width=larg * 0.92, color="#8c8c8c")
attesa = N_SIM_SBC / 10
for x0 in (0, 240):
    ax.plot([x0 - 0.5, x0 + 200.5], [attesa] * 2, color=COL_ACCENTO, lw=0.8, ls="--")
ax.text(100, max(max(classi["diff"]), max(classi["sigma"])) * 1.1, "differenza tra varietà",
        ha="center", fontsize=9)
ax.text(340, max(max(classi["diff"]), max(classi["sigma"])) * 1.1, "σ", ha="center", fontsize=9)
ax.text(440.5, attesa, " attese", color=COL_ACCENTO, fontsize=8, va="center")
ax.set_xticks([0, 100, 200, 240, 340, 440])
ax.set_xticklabels(["0", "100", "200", "0", "100", "200"])
ax.set_xlabel("rango del valore vero tra 200 draws a posteriori")
ax.set_ylabel(f"esperimenti (su {N_SIM_SBC})")
ax.set_title(f"SBC: ranghi compatibili con l'uniforme "
             f"(χ²: p = {p_chi2['diff']:.2f} e {p_chi2['sigma']:.2f})".replace(".", ","))
alto = max(max(classi["diff"]), max(classi["sigma"]))
ax.set_ylim(0, alto * 1.25)
assi_range(ax, [0, 440], [0, max(max(classi["diff"]), max(classi["sigma"]))])
salva_figura(fig, "cap40")
