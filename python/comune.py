"""Strumenti comuni agli script Python del manuale (versione CmdStanPy).

Ogni script ``python/capNN.py`` ripete il capitolo NN del libro: stessi dati, stesso modello Stan
(il file ``stan/NN_*.stan`` è lo stesso usato da R), stesso seme. Si lanciano dalla cartella del
progetto:

    python python/cap01.py

Uso tipico dentro uno script:

    from comune import modello, campiona, riassunto, leggi_csv, nuova_figura, salva_figura
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def _toolchain_windows() -> None:
    """Su Windows mette nel PATH make e g++ di Rtools (4.4 o più recente) prima di CmdStanPy.

    Rtools chiama il programma ``make.exe``; CmdStanPy cerca ``mingw32-make`` se la variabile
    d'ambiente MAKE non è impostata.
    """
    if os.name != "nt" or shutil.which("g++"):
        os.environ.setdefault("MAKE", "make")
        return
    for rt in sorted(Path("C:/").glob("rtools4*"), reverse=True):
        cartelle = [rt / "usr" / "bin", rt / "x86_64-w64-mingw32.static.posix" / "bin"]
        if all(c.is_dir() for c in cartelle):
            os.environ["PATH"] = os.pathsep.join(map(str, cartelle)) + os.pathsep + os.environ["PATH"]
            os.environ.setdefault("MAKE", "make")
            return


_toolchain_windows()

import cmdstanpy  # noqa: E402  (dopo aver sistemato il PATH)
import logging  # noqa: E402

# Solo avvisi ed errori di CmdStanPy (niente messaggi INFO a ogni compilazione e campionamento).
for _h in cmdstanpy.utils.get_logger().handlers:
    _h.setLevel(logging.WARNING)
# Lettere accentate leggibili anche nella console di Windows (cp1252).
import sys  # noqa: E402
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8")
# Tabelle stampate per intero, come in R.
pd.set_option("display.width", 160, "display.max_columns", 20)

# --- Percorsi ------------------------------------------------------------------------------------

RADICE = Path(__file__).resolve().parent.parent      # cartella del progetto
STAN = RADICE / "stan"                               # modelli Stan condivisi con R
DATI = RADICE / "dati"                               # dati del libro
DATI_PY = DATI / "python"                            # dati esportati da R per Python
BUILD = Path(__file__).resolve().parent / "_build"   # eseguibili compilati da CmdStanPy
GRAFICI = Path(__file__).resolve().parent / "grafici"

SEME = 123


def imposta_cmdstan() -> str:
    """Indica a CmdStanPy quale CmdStan usare.

    Ordine: variabile d'ambiente CMDSTAN, poi ~/.cmdstan/cmdstan-2.36.0 (la versione con cui sono
    stati verificati i numeri del libro), poi la scelta automatica di CmdStanPy.
    """
    candidati = [os.environ.get("CMDSTAN"),
                 os.path.expanduser("~/.cmdstan/cmdstan-2.36.0")]
    for c in candidati:
        if c and Path(c).is_dir():
            cmdstanpy.set_cmdstan_path(c)
            break
    return cmdstanpy.cmdstan_path()


imposta_cmdstan()


# --- Modelli -------------------------------------------------------------------------------------

def modello(nome: str, **opzioni) -> cmdstanpy.CmdStanModel:
    """Compila ``stan/<nome>.stan`` in ``python/_build`` (non tocca gli eseguibili di R).

    Ricompila solo se il file .stan è cambiato. ``opzioni`` passa a CmdStanModel (per esempio
    ``cpp_options={"STAN_OPENCL": True}`` per la GPU, vedi l'appendice "Da R a Python").
    """
    sorgente = STAN / f"{nome}.stan"
    if not sorgente.exists():
        raise FileNotFoundError(sorgente)
    BUILD.mkdir(exist_ok=True)
    copia = BUILD / sorgente.name
    if not copia.exists() or copia.read_bytes() != sorgente.read_bytes():
        shutil.copyfile(sorgente, copia)
    return cmdstanpy.CmdStanModel(stan_file=str(copia), **opzioni)


def campiona(mod: cmdstanpy.CmdStanModel, dati: dict, **opzioni) -> cmdstanpy.CmdStanMCMC:
    """Campiona con le impostazioni del libro: 4 catene in parallelo, seme 123, senza barra."""
    base = dict(chains=4, parallel_chains=4, seed=SEME, show_progress=False)
    base.update(opzioni)
    return mod.sample(data=dati, **base)


def riassunto(fit: cmdstanpy.CmdStanMCMC, variabili, probs=(0.05, 0.95)) -> pd.DataFrame:
    """Tabella come ``fit$summary()`` di cmdstanr: media, mediana, sd, quantili, R-hat, ESS."""
    if isinstance(variabili, str):
        variabili = [variabili]
    righe = []
    for v in variabili:
        d = fit.draws_pd(vars=[v])
        d = d[[c for c in d.columns if c == v or c.startswith(v + "[")]]
        for col in d.columns:
            x = d[col].to_numpy()
            righe.append({"variabile": col, "media": x.mean(), "mediana": np.median(x),
                          "sd": x.std(ddof=1),
                          f"q{int(probs[0]*100)}": np.quantile(x, probs[0]),
                          f"q{int(probs[1]*100)}": np.quantile(x, probs[1])})
    tab = pd.DataFrame(righe).set_index("variabile")
    diag = fit.summary()
    for col_out, col_in in (("rhat", "R_hat"), ("ess_bulk", "ESS_bulk"), ("ess_tail", "ESS_tail")):
        if col_in in diag.columns:
            tab[col_out] = diag.reindex(tab.index)[col_in]
    return tab.round(3)


def diagnostica(fit: cmdstanpy.CmdStanMCMC) -> None:
    """Stampa divergenze e superamenti di treedepth, come i messaggi di cmdstanr."""
    div = int(np.sum(fit.divergences))
    td = int(np.sum(fit.max_treedepths))
    print(f"Transizioni divergenti: {div}; superamenti di max_treedepth: {td}")


def leggi_csv(nome: str, **opzioni) -> pd.DataFrame:
    """Legge un CSV da ``dati/python/`` (esportato da R) o, se non c'è, da ``dati/``."""
    for cartella in (DATI_PY, DATI):
        f = cartella / nome
        if f.exists():
            return pd.read_csv(f, **opzioni)
    raise FileNotFoundError(f"{nome} non trovato in {DATI_PY} né in {DATI}. "
                            "Esegui prima: Rscript R/esporta_dati_python.R")


# --- Grafici in stile Tufte ----------------------------------------------------------------------

COL_DATI = "#404040"      # grigio scuro per i dati
COL_ACCENTO = "#B2182B"   # un solo colore d'accento
COL_TRATT = {"FR": "#0072B2", "VR": "#D55E00", "ZR": "#009E73"}   # Okabe-Ito
CARTA = "#fffff8"


def stile_tufte() -> None:
    """Stile matplotlib equivalente a ``tema_manuale()`` di R/stile_grafici.R."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.facecolor": CARTA, "figure.facecolor": CARTA, "savefig.facecolor": CARTA,
        "axes.edgecolor": "#666666", "axes.linewidth": 0.4,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False,
        "axes.titlelocation": "left", "axes.titlesize": 10.5,
        "axes.labelcolor": "#4d4d4d", "xtick.color": "#4d4d4d", "ytick.color": "#4d4d4d",
        "xtick.major.width": 0.4, "ytick.major.width": 0.4,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "legend.frameon": False,
    })


def assi_range(ax, x, y) -> None:
    """Assi 'range frame': le linee coprono solo l'intervallo dei dati."""
    ax.spines["bottom"].set_bounds(np.nanmin(x), np.nanmax(x))
    ax.spines["left"].set_bounds(np.nanmin(y), np.nanmax(y))
    ax.spines["bottom"].set_position(("outward", 4))
    ax.spines["left"].set_position(("outward", 4))


def nuova_figura(larghezza_cm: float = 16, altezza_cm: float = 10, **opzioni):
    """Figura delle dimensioni dei grafici del libro (16 x 10 cm)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stile_tufte()
    return plt.subplots(figsize=(larghezza_cm / 2.54, altezza_cm / 2.54), **opzioni)


def salva_figura(fig, nome: str) -> Path:
    """Salva in ``python/grafici/<nome>.png`` a 300 dpi."""
    GRAFICI.mkdir(exist_ok=True)
    f = GRAFICI / f"{nome}.png"
    fig.tight_layout()
    fig.savefig(f, dpi=300)
    print(f"Grafico salvato: {f.relative_to(RADICE)}")
    return f
