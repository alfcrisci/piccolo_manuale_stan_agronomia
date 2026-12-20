"""Capitolo 36 - Disegno aumentato: testimoni ripetuti e linee nuove (versione CmdStanPy).

Dati: agridat::scott.augmented, soia a Brookings (South Dakota), 1991: 4 varietà testimone
ripetute in 3 blocchi e 17 linee nuove presenti una sola volta (Scott e Milliken, 1993).
Esportati da R (R/esporta_csv/cap36.R) in dati/python/cap36_scott_augmented.csv e
cap36_genotipi.csv: l'ordine dei genotipi è quello di sort() in R (Bert prima di BSR101),
diverso da sorted() di Python, quindi si usano gli indici gen_i esportati.
Modello: stan/36_augmented.stan, lo stesso del capitolo.
Uso, dalla cartella del progetto:  python python/cap36.py
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from comune import (COL_ACCENTO, COL_DATI, campiona, diagnostica, leggi_csv, modello,
                    nuova_figura, riassunto, salva_figura)

pd.set_option("display.width", 160, "display.max_columns", 20)

# --- Dati ----------------------------------------------------------------------------------------
dat = leggi_csv("cap36_scott_augmented.csv")
gtab = leggi_csv("cap36_genotipi.csv")
print("Parcelle con testimoni (Y) e linee nuove (N):", dat["check"].value_counts().to_dict())

# --- Riferimento frequentista (analisi classica del disegno aumentato, come agricolae::DAU.test) -
# Come DAU.test: effetto del blocco = media dei testimoni nel blocco meno media generale dei
# testimoni; la media corretta di una linea nuova è il suo unico dato meno l'effetto del blocco.
# L'errore viene dall'ANOVA dei soli testimoni (genotipo + blocco).
chk = dat[dat["check"] == "Y"]
eff = (chk.groupby("block")["yield"].mean() - chk["yield"].mean()).to_dict()
mc = smf.ols("Q('yield') ~ C(gen) + C(block)", chk).fit()
nuove = dat[dat["check"] == "N"].copy()
nuove["media_corretta"] = nuove["yield"] - nuove["block"].map(eff)
print("Effetti dei blocchi (dai testimoni):", {k: round(float(v), 3) for k, v in eff.items()})
print(f"Errore dai testimoni: sigma = {np.sqrt(mc.scale):.1f} kg/ha")
print("Linee nuove, medie corrette (le prime 6 in ordine alfabetico):")
print(nuove.sort_values("gen", key=lambda s: s.str.lower())[["gen", "yield", "block",
                                                             "media_corretta"]]
      .head(6).round(3).to_string(index=False))

# --- Stima con Stan ------------------------------------------------------------------------------
mod = modello("36_augmented")
fit = campiona(mod, {"N": len(dat), "G": len(gtab), "B": 3, "gen": dat["gen_i"].to_numpy(),
                     "blk": dat["blk_i"].to_numpy(), "testimone": gtab["testimone"].to_numpy(),
                     "y": dat["yield"].to_numpy(dtype=float)},
               adapt_delta=0.95)
diagnostica(fit)
rh = fit.summary()["R_hat"].drop("lp__").dropna()
print(f"R-hat massimo: {rh.max():.4f}")
print(riassunto(fit, ["s_g", "s_b", "sigma"]))
resa = fit.stan_variable("resa")
ris = gtab.assign(resa=resa.mean(axis=0),
                  P_batte_testimoni=fit.stan_variable("batte_testimoni").mean(axis=0))
print(ris.sort_values("P_batte_testimoni", ascending=False).round(5).to_string(index=False))
corr = nuove.set_index("gen")["media_corretta"]
conf = ris.set_index("gen").loc[corr.index, "resa"]
print(f"Shrinkage: dispersione delle linee nuove {corr.std():.0f} kg/ha con l'analisi classica, "
      f"{conf.std():.0f} kg/ha con la gerarchia")

# --- Grafico: le 15 rese più alte, testimoni in evidenza -----------------------------------------
ordine = np.argsort(resa.mean(axis=0))[::-1][:15]
q = np.quantile(resa[:, ordine], [0.05, 0.5, 0.95], axis=0)
yy = np.arange(15)[::-1]
test = gtab["testimone"].to_numpy()[ordine] == 1
fig, ax = nuova_figura(16, 11)
for mask, col in ((~test, "#999999"), (test, COL_ACCENTO)):
    ax.hlines(yy[mask], q[0][mask], q[2][mask], color=col, lw=1.2)
    ax.plot(q[1][mask], yy[mask], "o", color=col if col != "#999999" else COL_DATI, ms=3.5)
etichette = ax.set_yticks(yy, gtab["gen"].to_numpy()[ordine])
for t, e in zip(test, ax.get_yticklabels()):
    e.set_color(COL_ACCENTO if t else COL_DATI)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.text(q[2].max(), yy[-1], "in rosso i testimoni\nmediana e intervallo al 90%",
        fontsize=8, color="#888888", ha="right", va="center")
p_bert = ris.set_index("gen").loc["Bert", "P_batte_testimoni"]
ax.set_xlabel("resa stimata nel blocco medio (kg/ha)")
ax.set_title(f"Nessuna linea nuova batte con sicurezza il miglior testimone:\n"
             f"la più promettente, Bert, ci riesce con probabilità {p_bert:.2f}", color=COL_DATI)
salva_figura(fig, "cap36")
