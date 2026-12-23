@@01|La media e la sua incertezza
**Testo.** Stima anche i gruppi `trt1` e `trt2` e calcola la probabilità che `trt2` pesi più del testimone.

**Soluzione.** È l'ANOVA a una via del capitolo 6: basta passare i tre gruppi di `PlantGrowth` al suo modello e leggere `diff_vs_testimone`.

```r
data(PlantGrowth)
g <- as.integer(factor(PlantGrowth$group, levels = c("ctrl", "trt1", "trt2")))
fit <- cmdstan_model("stan/06_anova_una_via.stan")$sample(
  data = list(N = 30, J = 3, g = g, y = PlantGrowth$weight),
  chains = 4, parallel_chains = 4, seed = 123)
d <- fit$draws("diff_vs_testimone", format = "df")
mean(d$`diff_vs_testimone[2]` > 0)       # P(trt2 > ctrl)
mean(d$`diff_vs_testimone[1]` < 0)       # P(trt1 < ctrl)
```

**Risultato sui dati reali.**

| Confronto | Differenza (g) | Intervallo 95% | Probabilità |
| --- | --- | --- | --- |
| trt1 − ctrl | −0,38 | −0,96 … 0,19 | P(trt1 < ctrl) = 0,91 |
| trt2 − ctrl | +0,50 | −0,09 … 1,10 | P(trt2 > ctrl) = 0,95 |

**Commento.** Il test t classico tra `trt2` e `ctrl` dà p ≈ 0,048, appena sotto la soglia di 0,05: verrebbe letto come “significativo”, ma sarebbe bastato pochissimo per leggere il contrario. La posteriori non ha bisogno di una soglia: c'è il 95% di probabilità che `trt2` pesi di più, con un guadagno plausibile da quasi zero a 1,1 g.

@@02|Una proporzione: la binomiale
**Testo.** Le capsule dello stesso estratto variano più di quanto preveda la binomiale? Confronta la varianza delle proporzioni osservate con `p * (1 - p) / n`.

**Soluzione.** Non serve Stan: è un controllo descrittivo sui dati.

```r
data(crowder.seeds)
library(dplyr)
crowder.seeds |> group_by(extract) |>
  summarise(p = sum(germ) / sum(n),
            var_osservata = var(germ / n),
            var_binomiale = mean(p * (1 - p) / n),
            rapporto = var_osservata / var_binomiale)
```

**Risultato sui dati reali.**

| Estratto | Capsule | Varianza osservata | Varianza binomiale attesa | Rapporto |
| --- | --- | --- | --- | --- |
| bean | 10 | 0,025 | 0,012 | 2,1 |
| cucumber | 11 | 0,029 | 0,013 | 2,3 |

**Commento.** Le proporzioni variano circa il doppio di quanto prevede la binomiale: c'è sovradispersione, e gli intervalli del capitolo 2 sono troppo stretti. Parte della variabilità viene dal genotipo (ignorato nel capitolo 2), parte dalle capsule: il capitolo 18 la modella con un effetto casuale.

@@03|Regressione robusta con errori Student t
**Testo.** Togli dai dati gli anni anomali 1983, 1988 e 1993 e stima il modello normale: come si confrontano trend e `sigma` con quelli del modello t stimato su tutti gli anni?

**Soluzione.** Basta filtrare i dati e usare lo stesso file con `robusta = 0`.

```r
dat2 <- subset(dat, !year %in% c(1983, 1988, 1993))
lista2 <- list(N = nrow(dat2), anno = dat2$year, y = dat2$y, H = 5, anno_prev = 2012:2016)
fit_n2 <- m03$sample(data = c(lista2, robusta = 0), chains = 4, parallel_chains = 4, seed = 123, refresh = 0)
fit_n2$summary(c("b", "sigma"))
```

**Risultato sui dati reali** (mais in Iowa, 1960–2011)

| Modello | Anni | Trend (t/ha per anno) | sigma (t/ha) |
| --- | --- | --- | --- |
| Normale | tutti (52) | 0,124 (0,107 … 0,141) | 0,93 (0,77 … 1,14) |
| Student t | tutti (52) | 0,125 (0,111 … 0,139) | 0,71 (0,49 … 0,97) |
| Normale | senza 1983, 1988, 1993 (49) | 0,127 (0,115 … 0,138) | 0,65 (0,53 … 0,80) |

Nessuna divergenza in nessuno dei tre modelli.

**Commento.** Il modello t su tutti i dati dà quasi lo stesso risultato del modello normale da cui gli anni anomali sono stati tolti a mano: trend praticamente identico e `sigma` vicino. È il vantaggio della regressione robusta: invece di decidere noi quali anni scartare, scelta soggettiva e difficile da giustificare, li lascia nei dati con un peso ridotto e lo dichiara. Con la normale su tutti gli anni, invece, `sigma` è gonfiata del 30% e tutti gli intervalli di previsione sono troppo larghi negli anni normali.

@@04|Regressione lineare semplice
**Testo.** Usa `x` al posto di `xc` (senza centrare) e confronta `ess_bulk` di `a` e `b`.

**Soluzione.** Nel file `esercizi/stan/es04_non_centrata.stan` cambia una riga di `transformed data`: `vector[N] xc = x;`. Ora `a_c` è la resa a dose zero, non alla dose media, e quindi in `generated quantities` l'intercetta diventa semplicemente `a = a_c`.

```r
d99 <- subset(lasrosas.corn, year == 1999)
lista <- list(N = nrow(d99), x = d99$nitro, y = d99$yield)
f_cen <- cmdstan_model("stan/04_regressione.stan")$sample(data = lista, seed = 123)
f_non <- cmdstan_model("esercizi/stan/es04_non_centrata.stan")$sample(data = lista, seed = 123)
f_cen$summary(c("a_c", "b"))[, c("variable", "ess_bulk")]
f_non$summary(c("a_c", "b"))[, c("variable", "ess_bulk")]
cor(f_non$draws("a_c", format = "matrix"), f_non$draws("b", format = "matrix"))
```

**Risultato sui dati reali.**

| Versione | ESS bulk di a | ESS bulk di b | Correlazione tra a_c e b |
| --- | --- | --- | --- |
| Centrata | 3739 | 3784 | −0,02 |
| Non centrata | 1738 | 1768 | −0,83 |

Le stime e il LOO (−6146,3 in entrambi i casi) sono identiche, nessuna divergenza.

**Commento.** Senza centrare, intercetta e pendenza diventano fortemente correlate (se la pendenza sale, la resa a dose zero deve scendere) e il campionatore si muove più lentamente: l'ESS si dimezza. Qui il danno è piccolo perché il modello è semplice; nei modelli gerarchici la stessa correlazione può causare divergenze. Centrare le covariate costa una riga e conviene sempre.

@@05|Regressione multipla
**Testo.** Aggiungi l'interazione azoto × topografia: la risposta all'azoto è diversa nelle zone basse?

**Soluzione.** Il modello del capitolo 5 accetta qualunque matrice `X`: basta aggiungere le colonne di interazione (azoto standardizzato × indicatrice di zona; la zona di riferimento è `E`).

```r
d99 <- subset(lasrosas.corn, year == 1999)
z <- function(v) (v - mean(v)) / sd(v)
X <- model.matrix(~ z(nitro) * topo + z(bv), data = d99)[, -1]   # 8 colonne
fit <- cmdstan_model("stan/05_regressione_multipla.stan")$sample(
  data = list(N = nrow(d99), K = ncol(X), X = X, y = d99$yield), seed = 123)
fit$summary("beta")
```

**Risultato sui dati reali** (q/ha per una deviazione standard di azoto, cioè 44 kg/ha)

| Zona | Risposta all'azoto | Differenza dalla zona E |
| --- | --- | --- |
| E (riferimento) | 2,3 (1,7 … 2,9) | — |
| HT (rilievi) | 4,1 | +1,8 (1,0 … 2,7) |
| LO (zone basse) | 2,4 | +0,1 (−0,6 … 0,9) |
| W | 3,3 | +1,0 (0,3 … 1,7) |

R² bayesiano 0,62 (0,60 … 0,64).

**Commento.** No: nelle zone basse la risposta all'azoto è uguale a quella della zona E (differenza vicina a zero). Rispondono di più i rilievi (HT, quasi il doppio) e la zona W. Una spiegazione plausibile, da verificare in campo: nelle zone basse acqua e sostanza organica rendono il suolo già più fertile, mentre sui rilievi l'azoto è più limitante. Per la concimazione a dose variabile l'azoto in più va sui rilievi, non nelle zone basse. L'interazione si stima bene perché i dati sono molti (1739 punti).

@@06|ANOVA a una via
**Testo.** Permetti una varianza diversa per ogni trattamento. Con 3 repliche per gruppo, che cosa succede agli intervalli?

**Soluzione.** In `esercizi/stan/es06_varianze.stan` cambiano due righe: `vector<lower=0>[J] sigma;` e `y ~ normal(mu[g], sigma[g]);`.

```r
data(sweetpotato, package = "agricolae")
g <- as.integer(factor(sweetpotato$virus, levels = c("oo", "cc", "fc", "ff")))
fit <- cmdstan_model("esercizi/stan/es06_varianze.stan")$sample(
  data = list(N = 12, J = 4, g = g, y = sweetpotato$yield), seed = 123)
fit$summary(c("sigma", "diff_vs_testimone"))
```

**Risultato sui dati reali** (t/ha)

| Trattamento | sd stimata | Differenza dal testimone oo |
| --- | --- | --- |
| oo (testimone) | 5,6 (2,3 … 13,2) | — |
| cc | 4,9 (1,9 … 12,2) | −12,1 (−21,2 … −2,4) |
| fc | 3,4 (1,2 … 9,1) | −23,6 (−31,4 … −14,7) |
| ff | 8,0 (3,6 … 17,0) | −0,7 (−12,6 … 11,3) |

**Commento.** Con 3 repliche ogni deviazione standard ha un intervallo molto largo, con un limite inferiore tra 1 e 4 t/ha e uno superiore tra 9 e 17 t/ha: i dati non bastano a stimare quattro varianze. Gli intervalli delle differenze si allargano rispetto al modello con varianza comune, che “presta” informazione tra i gruppi. Le conclusioni principali (fc e cc riducono la resa) restano. Con poche repliche conviene la varianza comune, oppure varianze gerarchiche.

@@07|ANOVA con un modello generico
**Testo.** Sostituisci `K` con i contrasti a coppie `pairs(mm)@linfct`: ora `mu` contiene tutte le differenze tra genotipi.

**Soluzione.** Il modello del capitolo 7 calcola `K * beta` in `generated quantities`, quindi basta cambiare la matrice passata come dato.

```r
mm <- emmeans(lm(Yield ~ Genotype + Block, data = dataset), ~ Genotype)
K <- pairs(mm)@linfct                      # una riga per ogni coppia
stan_dati$K <- K; stan_dati$Q <- nrow(K)
fit2 <- m6$sample(data = stan_dati, chains = 4, parallel_chains = 4, seed = 123)
fit2$summary("mu")                          # ora mu[q] = differenza della coppia q
```

**Risultato.** Questo esercizio non è stato eseguito qui: il dataset `WinterWheat` del pacchetto `statforbiology` non si può scaricare dall'ambiente di verifica. Con 8 genotipi si ottengono 28 differenze, nello stesso ordine e con gli stessi nomi di `pairs(mm)`; le medie a posteriori coincidono con le stime di `emmeans` (priors vaghe), mentre gli intervalli sono intervalli di credibilità.

**Commento.** È il vantaggio dell'approccio con la matrice dei contrasti: lo stesso modello Stan risponde a domande diverse senza essere riscritto.

@@08|Confronti multipli
**Testo.** Stima le medie con il modello del capitolo 7 (senza gerarchia) e confronta la matrice `P`: quale coppia cambia giudizio?

**Soluzione.**

```r
f6 <- m6$sample(data = stan_dati, chains = 4, parallel_chains = 4, seed = 123)
M6 <- f6$draws("mu", format = "matrix")    # medie non gerarchiche
M7 <- fit$draws("mu", format = "matrix")   # medie gerarchiche (capitolo 8)
P <- function(M) outer(1:ncol(M), 1:ncol(M), Vectorize(function(i, j) mean(M[, i] > M[, j])))
P6 <- P(M6); P7 <- P(M7)
which(abs(P6 - P7) > 0.1 & (P6 > 0.95 | P7 > 0.95), arr.ind = TRUE)
```

**Risultato.** Non eseguito qui, per lo stesso motivo dell'esercizio 7. Quello che ci si attende, e che si osserva in genere: con la gerarchia le medie estreme vengono avvicinate alla media generale, quindi alcune coppie che nel modello senza gerarchia superavano P = 0,95 scendono sotto la soglia. Cambiano giudizio soprattutto le coppie tra genotipi estremi e genotipi vicini alla media.

**Commento.** La gerarchia è il modo bayesiano di proteggersi dai falsi positivi dei confronti multipli: invece di correggere le soglie, rende più prudenti le stime.

@@09|Modello a intercetta casuale
**Testo.** Ripeti con l'ambiente `E3`: le conclusioni su `sigma_b` cambiano?

**Soluzione.**

```r
dat <- subset(omer.sorghum, env == "E3")
lista <- list(N = nrow(dat), J = 18, B = 4, g = as.integer(dat$gen),
              blk = as.integer(dat$rep), y = dat$yield / 1000)
fit_nc <- m_nc$sample(data = lista, seed = 123, adapt_delta = 0.99)
fit_nc$summary(c("sigma_b", "sigma", "icc"))
```

**Risultato sui dati reali** (t/ha)

| Parametro | Media | Intervallo 95% |
| --- | --- | --- |
| sigma_b (blocchi) | 0,10 | 0,01 … 0,37 |
| sigma (residuo) | 0,16 | 0,14 … 0,20 |
| icc | 0,26 | 0,00 … 0,83 |

Nessuna divergenza con la versione non centrata; R-hat 1,01.

**Commento.** Con 4 blocchi `sigma_b` è molto incerto: l'intervallo comprende sia blocchi quasi inutili sia blocchi che spiegano gran parte della variabilità. È il messaggio generale: con pochi livelli una varianza si stima male, e la prior conta. Per questo la parametrizzazione non centrata, che regge bene anche quando `sigma_b` è vicino a zero, è la scelta sicura.

@@10|Split-plot
**Testo.** Calcola in `generated quantities` l'effetto dell'azoto per ogni varietà: `mu[, 4] - mu[, 1]`.

**Soluzione.** Si può aggiungere la riga al file Stan oppure, più semplicemente, calcolarla dai campioni in R.

```r
mu <- fit$draws("mu", format = "matrix")    # colonne mu[a, v]
effetto <- sapply(1:3, function(a) mu[, sprintf("mu[%d,4]", a)] - mu[, sprintf("mu[%d,1]", a)])
colnames(effetto) <- c("Golden Rain", "Marvellous", "Victory")
posterior::summarise_draws(posterior::as_draws_matrix(effetto))
```

**Risultato sui dati reali** (`nlme::Oats`, t/ha, da 0 a 0,6 cwt di N)

| Varietà | Effetto dell'azoto | Intervallo 95% |
| --- | --- | --- |
| Golden Rain | 1,00 | 0,64 … 1,36 |
| Marvellous | 0,90 | 0,56 … 1,26 |
| Victory | 1,05 | 0,69 … 1,41 |

**Commento.** L'azoto aumenta la resa di circa 1 t/ha in tutte e tre le varietà, con intervalli molto sovrapposti: nessuna interazione varietà × azoto rilevante, come nell'ANOVA classica.

@@11|Pendenze casuali
**Testo.** Qual è la probabilità che la risposta all'azoto a Knoxville nel 1966 sia inferiore a 5 q/ha per 100 kg di N?

**Soluzione.**

```r
p <- fit$draws("pendenza_campo[10]", format = "matrix")   # Knoxville 1966
mean(p < 5)
```

**Risultato sui dati reali.** La pendenza di Knoxville 1966 è 7,3 q/ha per 100 kg N (da −4,4 a 21,5); la probabilità che sia sotto 5 è **0,41**. Per confronto, gli altri campi vanno da 12 (Knoxville 1965) a 30 q/ha (Jackson 1963).

**Commento.** Knoxville 1966 è il campo che risponde meno, ma l'incertezza è ampia. Il modello gerarchico avvicina la sua pendenza a quella media: senza gerarchia la stima sarebbe ancora più bassa e più incerta.

@@12|Regressione logistica
**Testo.** Confronta la devianza residua del `glm` con i gradi di libertà: c'è sovradispersione?

**Soluzione.**

```r
m <- glm(cbind(germ, n - germ) ~ gen * extract, family = binomial, data = crowder.seeds)
deviance(m); df.residual(m); deviance(m) / df.residual(m)
```

**Risultato sui dati reali.** Devianza residua 33,3 con 17 gradi di libertà: rapporto **1,96**.

**Commento.** Un rapporto vicino a 2 indica che le capsule variano il doppio di quanto prevede la binomiale (lo stesso risultato dell'esercizio 2). È il classico esempio di Crowder (1978): il capitolo 18 aggiunge l'effetto casuale della capsula, e l'esercizio 18 mostra di quanto si allargano gli intervalli.

@@13|Conteggi: Poisson e binomiale negativa
**Testo.** Probabilità che l'insetticida C riduca gli insetti di almeno l'80% rispetto ad A.

**Soluzione.**

```r
r <- fit_nb$draws("rapporto_vs_1[2]", format = "matrix")   # C / A
mean(r < 0.2)
```

**Risultato sui dati reali** (`InsectSprays`). Il rapporto C/A è 0,15 (0,09 … 0,22): C lascia in media il 15% degli insetti di A. La probabilità di una riduzione di almeno l'80% è **0,93**.

**Commento.** Una soglia agronomica (“almeno l'80%”) diventa una probabilità diretta, senza test di equivalenza o di superiorità costruiti apposta.

@@14|Dose-risposta
**Testo.** Rendi anche `d` specifico per erbicida, aggiungi `log_lik` e confronta i due modelli con LOO.

**Soluzione.** `esercizi/stan/es14_d_comune.stan` (il modello del capitolo con `log_lik`) e `esercizi/stan/es14_d_specifico.stan` (con `vector<lower=0>[H] d;` e `d[erb]` nella media).

```r
lista <- list(N = nrow(S.alba), H = 2, erb = as.integer(S.alba$Herbicide),
              dose = S.alba$Dose, y = S.alba$DryMatter)
f_a <- cmdstan_model("esercizi/stan/es14_d_comune.stan")$sample(data = lista, seed = 123)
f_b <- cmdstan_model("esercizi/stan/es14_d_specifico.stan")$sample(data = lista, seed = 123)
loo::loo_compare(f_a$loo(), f_b$loo())
```

**Risultato sui dati reali.**

| Modello | Asintoto superiore d (g/vaso) | LOO (elpd) |
| --- | --- | --- |
| d comune | 3,86 | −33,6 |
| d per erbicida | 3,81 (bentazone) e 3,91 (glifosate) | −34,5 |

**Commento.** I due asintoti sono quasi uguali e il modello più semplice prevede un po' meglio: il testimone non trattato è lo stesso per i due erbicidi, quindi `d` comune ha anche senso agronomico. LOO premia la semplicità quando il parametro in più non serve.

@@15|Trend con errori AR(1)
**Testo.** Confronta con i dati reali del Kansas 2012–2016: sono dentro l'intervallo di previsione?

**Soluzione.**

```r
reali <- c(42, 38, 28, 37, 57) * 0.06725          # bu/acro -> t/ha (NASS)
yp <- fit$draws("y_prev", format = "matrix")
data.frame(anno = 2012:2016, reale = reali,
           q05 = apply(yp, 2, quantile, 0.05), q95 = apply(yp, 2, quantile, 0.95))
```

**Risultato sui dati reali** (t/ha)

| Anno | Reale | Previsione | Intervallo 90% | Dentro? |
| --- | --- | --- | --- | --- |
| 2012 | 2,82 | 2,64 | 1,97 … 3,31 | sì |
| 2013 | 2,56 | 2,70 | 2,00 … 3,41 | sì |
| 2014 | 1,88 | 2,72 | 2,02 … 3,41 | no (siccità e gelate) |
| 2015 | 2,49 | 2,74 | 2,04 … 3,45 | sì |
| 2016 | 3,83 | 2,76 | 2,07 … 3,45 | no (record storico) |

Fonte dei valori reali: USDA NASS, tramite la tabella delle statistiche del frumento del Kansas.

**Commento.** Tre anni su cinque cadono dentro l'intervallo al 90%: per cinque anni ce ne aspetteremmo circa quattro e mezzo. Gli anni fuori sono eventi estremi (2014 siccità, 2016 record), che un trend con errori normali non prevede. Un modello con errori a code più pesanti (Student t) o con covariate meteo farebbe meglio.

@@16|Controllare il modello
**Testo.** Aggiungi `log_lik` al modello del capitolo 15 e confronta con LOO il trend con errori AR(1) e il trend con errori indipendenti.

**Soluzione.** Con errori AR(1) la verosimiglianza di ogni anno va scritta condizionata all'anno precedente; è quello che fa `esercizi/stan/es16_ar1.stan`. L'altro modello è `esercizi/stan/es16_indipendenti.stan`.

```r
lista <- list(T = nrow(dat), anno = dat$year, y = dat$y, H = 5)
f_ar  <- cmdstan_model("esercizi/stan/es16_ar1.stan")$sample(data = lista, seed = 123)
f_ind <- cmdstan_model("esercizi/stan/es16_indipendenti.stan")$sample(data = lista[1:3], seed = 123)
loo::loo_compare(f_ar$loo(), f_ind$loo())
```

**Risultato sui dati reali** (Kansas dal 1970)

| Modello | LOO (elpd) | Pareto k massimo |
| --- | --- | --- |
| Errori AR(1) | −20,7 | 0,31 |
| Errori indipendenti | −20,0 | 0,29 |

**Commento.** I due modelli prevedono allo stesso modo (differenza 0,7 con errore standard di circa 4): la correlazione tra anni nel Kansas è debole. A parità di previsione si sceglie il più semplice; l'AR(1) resta utile quando gli scarti sono chiaramente correlati, cosa che si verifica con il grafico dei residui. Nota tecnica: per serie temporali il LOO valuta “togli un anno”, non “prevedi il futuro”; per la previsione vera si usa la validazione in avanti (`loo::lfo`).

@@17|Misure ripetute
**Testo.** Sostituisci le medie per data con una curva logistica di crescita per trattamento.

**Soluzione.** `esercizi/stan/es17_logistica_crescita.stan`: per ogni trattamento un peso finale `A`, un giorno di crescita più rapida `m` e una scala `s`, con un peso iniziale `L` comune; resta la correlazione tra rilievi della stessa pianta.

```stan
row_vector[T] mu = to_row_vector(L + (A[k] - L) ./ (1 + exp(-(giorno - m[k]) / s[k])));
```

```r
Y <- tidyr::pivot_wider(pederson.lettuce.repeated, id_cols = plant, names_from = day, values_from = weight)
trt <- pederson.lettuce.repeated$trt[match(Y$plant, pederson.lettuce.repeated$plant)]
fit <- cmdstan_model("esercizi/stan/es17_logistica_crescita.stan")$sample(
  data = list(P = nrow(Y), T = ncol(Y) - 1, K = 3, trt = as.integer(trt),
              giorno = as.numeric(names(Y)[-1]), Y = as.matrix(Y[, -1])), seed = 123)
```

**Risultato sui dati reali** (`agridat::pederson.lettuce.repeated`, peso in g)

| Trattamento | Peso finale A | Giorno di crescita più rapida m | Scala s (giorni) |
| --- | --- | --- | --- |
| T1 | 114 (104 … 130) | 35 | 10,6 |
| T2 | 114 (101 … 133) | 37 | 11,1 |
| T3 | 89 (84 … 95) | 28 | 7,7 |

Differenza di peso finale T3 − T1: −25 g (−42 … −14). Nessuna divergenza.

**Commento.** Tre parametri con un significato biologico al posto di undici medie: T3 accelera prima e resta più basso, T1 e T2 sono indistinguibili. Attenzione però: al giorno 40 le piante crescono ancora (si vede nel grafico), quindi il peso finale `A` è un'estrapolazione oltre i dati, e i suoi intervalli larghi lo dicono. Per stimare bene un plateau servono rilievi che lo raggiungano.

@@18|Logistica a effetti misti
**Testo.** Confronta gli intervalli delle probabilità con quelli del capitolo 12 (senza effetto casuale): quanto erano troppo stretti?

**Soluzione.**

```r
p17 <- fit$draws("p_media", format = "matrix")      # capitolo 18
d11 <- fit11$draws(c("alpha", "beta"), format = "df")    # capitolo 12
p11 <- with(d11, cbind(plogis(alpha),                             # O73 : bean
                       plogis(alpha + `beta[2]`),                 # O73 : cucumber
                       plogis(alpha + `beta[1]`),                 # O75 : bean
                       plogis(alpha + `beta[1]` + `beta[2]` + `beta[3]`)))
larghezza <- function(x) diff(quantile(x, c(0.025, 0.975)))
apply(p17, 2, larghezza) / apply(p11, 2, larghezza)
```

**Risultato sui dati reali** (ampiezza dell'intervallo 95% della probabilità di germinazione)

| Genotipo : estratto | Capitolo 12 | Capitolo 18 | Rapporto |
| --- | --- | --- | --- |
| O73 : bean | 0,165 | 0,234 | 1,4 |
| O73 : cucumber | 0,157 | 0,226 | 1,4 |
| O75 : bean | 0,112 | 0,193 | 1,7 |
| O75 : cucumber | 0,104 | 0,171 | 1,6 |

**Commento.** Ignorando le capsule, gli intervalli erano dal 30 al 40% troppo stretti. È la conseguenza pratica della sovradispersione degli esercizi 2 e 12: precisione dichiarata che i dati non hanno.

@@19|Conteggi con effetti casuali
**Testo.** Togli l'effetto di osservazione (`sigma_e`) e confronta i due modelli con LOO.

**Soluzione.** `esercizi/stan/es19_oss.stan` ha un interruttore `oss`: con `oss = 1` c'è l'effetto di osservazione, con `oss = 0` no.

```r
lista <- list(N = 25, J = 5, R = 5, C = 5, g = as.integer(dat$trt),
              riga = dat$row, colonna = dat$col, y = dat$worms)
m18 <- cmdstan_model("esercizi/stan/es19_oss.stan")
f1 <- m18$sample(data = c(lista, oss = 1), seed = 123, adapt_delta = 0.99)
f0 <- m18$sample(data = c(lista, oss = 0), seed = 123, adapt_delta = 0.99)
loo::loo_compare(f1$loo(), f0$loo())
```

**Risultato sui dati reali** (`agridat::cochran.wireworms`)

| Modello | LOO (elpd) | Pareto k massimo |
| --- | --- | --- |
| Con effetto di osservazione | −60,9 | 0,80 |
| Senza | −63,2 | 1,11 |

**Commento.** Il modello con effetto di osservazione prevede un po' meglio e, soprattutto, ha Pareto k più bassi: senza di esso alcune parcelle con molte larve sono “sorprendenti” per la Poisson. La differenza è piccola rispetto all'incertezza, ma va nella direzione attesa per conteggi di insetti, che sono quasi sempre sovradispersi.

@@20|Dose-risposta a effetti misti
**Testo.** Aggiungi le curve del diuron con un `log_e0` e un `d0` per erbicida, ma le stesse `tau`.

**Soluzione.** `esercizi/stan/es20_due_erbicidi.stan`: ogni saggio appartiene a un erbicida (`erb_saggio`); medie per erbicida, variabilità tra saggi comune.

```r
her <- tapply(spinach$HERBICIDE, spinach$CURVE, function(x) x[1])
fit <- cmdstan_model("esercizi/stan/es20_due_erbicidi.stan")$sample(
  data = list(N = nrow(spinach), E = 5, H = 2,
              erb_saggio = as.integer(factor(her, levels = c("bentazon", "diuron"))),
              esp = spinach$CURVE, dose = spinach$DOSE, y = spinach$SLOPE),
  seed = 123, adapt_delta = 0.99)
fit$summary(c("ED50_medio", "rapporto_ED50", "tau_e", "tau_d"))
```

**Risultato sui dati reali** (`drc::spinach`, 5 saggi)

| Parametro | Bentazone | Diuron |
| --- | --- | --- |
| ED50 medio (µmol/l) | 1,63 (1,15 … 2,39) | 0,21 (0,16 … 0,30) |
| Pendenza b | 0,56 | 1,78 |

Rapporto ED50 bentazone/diuron: 8,0 (4,8 … 12,2). Variabilità tra saggi: `tau_e` 0,14, `tau_d` 0,49. Nessuna divergenza con `adapt_delta = 0.99`.

**Commento.** Il diuron è circa 8 volte più attivo del bentazone. Con 2–3 saggi per erbicida le `tau` non si stimerebbero separatamente; condividerle tra erbicidi è un'ipotesi ragionevole (la variabilità tra saggi dipende dal laboratorio, non dalla molecola) e permette di stimarle.

@@21|Prove multi-ambiente
**Testo.** Calcola per ogni clone la probabilità di essere il migliore.

**Soluzione.**

```r
M <- fit$draws("mu", format = "matrix")            # medie dei 28 cloni
p_migliore <- colMeans(M == apply(M, 1, max))
sort(p_migliore, decreasing = TRUE)[1:6]
```

**Risultato sui dati reali** (`agricolae::plrv`, t/ha)

| Clone | Resa media | P(migliore) |
| --- | --- | --- |
| Unica | 38,2 | 0,28 |
| 141.28 | 37,8 | 0,22 |
| 235.6 | 37,5 | 0,19 |
| 319.20 | 36,1 | 0,09 |
| 157.26 | 35,6 | 0,06 |
| 427.7 | 35,4 | 0,05 |

**Commento.** Nessun clone è “il migliore” con sicurezza: tre cloni si dividono quasi il 70% della probabilità. È un'informazione più onesta della sola classifica delle medie, e utile per decidere quali cloni portare all'anno successivo.

@@22|Spline penalizzate
**Testo.** Prova con `df = 30`: grazie alla penalizzazione la curva resta liscia.

**Soluzione.**

```r
B <- splines::bs(dat$year, df = 30, intercept = TRUE)
fit30 <- cmdstan_model("stan/22_spline.stan")$sample(
  data = list(T = nrow(dat), K = 30, Bmat = B, y = dat$y), seed = 123)
fit30$summary(c("tau", "sigma"))
```

**Risultato sui dati reali** (Kansas, tutta la serie). `tau` = 0,20 (0,13 … 0,31), `sigma` = 0,27 (0,24 … 0,31) t/ha; una sola divergenza.

**Commento.** Con 30 basi una regressione non penalizzata inseguirebbe ogni anno. Qui `tau` piccolo tiene vicini i coefficienti adiacenti e la curva resta liscia: il numero di nodi conta poco, conta la penalizzazione, stimata dai dati.

@@23|Punto di cambiamento
**Testo.** Permetti una `sigma` diversa prima e dopo `cp`. Cambia la stima dell'anno del cambiamento?

**Soluzione.** In `esercizi/stan/es23_due_sigma.stan` il passaggio da `sigma1` a `sigma2` è graduale (una logistica di circa 2 anni). Con un salto netto il primo tentativo è fallito: R-hat 2,6 e ESS 5, perché la posteriori di `cp` diventa a gradini e le catene restano bloccate in modi diversi.

```stan
vector[T] w = inv_logit(2 * (anno - cp));
y ~ normal(mu, (1 - w) * sigma1 + w * sigma2);
```

```r
fit <- cmdstan_model("esercizi/stan/es23_due_sigma.stan")$sample(
  data = list(T = nrow(dat), anno = dat$year, y = dat$y), seed = 123, adapt_delta = 0.99)
```

**Risultato sui dati reali** (mais in Iowa, `agridat::nass.corn`)

| Modello | Anno del cambiamento | sd prima | sd dopo |
| --- | --- | --- | --- |
| Una sola sigma (capitolo) | 1947,5 (1943 … 1951) | — | — |
| Due sigma | 1939,3 (1935 … 1947) | 0,38 t/ha | 0,89 t/ha |

Rapporto tra le sd: 2,4 (1,8 … 3,1). Nessuna divergenza, R-hat 1,004.

**Commento.** Sì, cambia: con una variabilità più grande dopo il cambiamento il modello non deve più “spiegare” la dispersione crescente con la pendenza, e colloca l'inizio della crescita qualche anno prima, verso la fine degli anni Trenta (arrivo degli ibridi). Le rese moderne sono più variabili anche in termini assoluti: un risultato agronomicamente plausibile, perché la stessa siccità costa più tonnellate quando la resa è alta.

@@24|Trend locale lineare
**Testo.** Stima la versione centrata e confronta R-hat e divergenze. Poi confronta la previsione con le rese reali dell'Illinois 2012–2016.

**Soluzione.**

```r
lista <- list(T = nrow(dat), y = dat$y, H = 5)
f_nc <- cmdstan_model("stan/24_trend_locale.stan")$sample(data = lista, seed = 123, adapt_delta = 0.99)
f_c  <- cmdstan_model("stan/24_trend_locale_centrata.stan")$sample(data = lista, seed = 123, adapt_delta = 0.99)
reali <- c(43, 49, 56, 56, 59) * 0.06725            # bu/acro -> t/ha (NASS)
```

**Risultato sui dati reali.**

| Versione | Divergenze | R-hat massimo | ESS minimo |
| --- | --- | --- | --- |
| Non centrata | 10 | 1,006 | 1119 |
| Centrata | 1 | 1,42 | 7 |

| Anno | Reale (t/ha) | Previsione | Intervallo 95% | Dentro? |
| --- | --- | --- | --- | --- |
| 2012 | 2,89 | 3,27 | 2,79 … 3,74 | sì |
| 2013 | 3,30 | 3,30 | 2,81 … 3,80 | sì |
| 2014 | 3,77 | 3,33 | 2,82 … 3,85 | sì |
| 2015 | 3,77 | 3,36 | 2,84 … 3,88 | sì |
| 2016 | 3,97 | 3,38 | 2,84 … 3,94 | appena fuori |

Fonti dei valori reali: Illinois State Climatologist (2012), farmdoc e University of Illinois Extension (2013–2016), da dati USDA NASS.

**Commento.** La versione centrata ha poche divergenze ma non converge (R-hat 1,42, ESS 7): un caso in cui contare le divergenze non basta e bisogna guardare R-hat ed ESS. Le previsioni coprono bene i cinque anni, ma sottostimano la ripresa 2014–2016: il trend locale si adatta lentamente, e 2016 era un record.

@@25|Trend gerarchico
**Testo.** Aggiungi gli errori AR(1) del capitolo 15 dentro ogni stato: gli intervalli dei trend si allargano?

**Soluzione.** `esercizi/stan/es25_ar1.stan`: un `phi` comune; per ogni stato la verosimiglianza del primo anno usa la varianza stazionaria `sigma / sqrt(1 - phi^2)`, quella degli altri anni è condizionata all'anno precedente.

```r
Y <- with(subset(nass.wheat, state %in% stati & year >= 1980),
          tapply(yield * 0.06725, list(state, year), mean))
fit <- cmdstan_model("esercizi/stan/es25_ar1.stan")$sample(
  data = list(L = 6, T = ncol(Y), anno = as.numeric(colnames(Y)), Y = Y), seed = 123)
fit$summary(c("b0", "tau_b", "phi", "b"))
```

**Risultato sui dati reali** (frumento, 6 stati delle Grandi Pianure dal 1980). `phi` = 0,24 (0,08 … 0,40): gli scarti di anni vicini sono debolmente correlati. Trend medio `b0` = 0,015 t/ha per anno (−0,003 … 0,033); i trend dei singoli stati vanno da 0,002 (Oklahoma) a 0,034 t/ha per anno (South Dakota).

**Commento.** Gli intervalli dei trend si allargano di circa il 20–35% rispetto al capitolo 25 (South Dakota: da 0,022 … 0,052 a 0,014 … 0,054), perché con errori correlati ogni anno porta un po' meno informazione indipendente. Con `phi` = 0,24 l'effetto è modesto; con serie più autocorrelate ignorare l'AR(1) darebbe trend falsamente precisi.

@@26|Stabilità (Finlay-Wilkinson e Shukla)
**Testo.** Le pendenze bayesiane sono più vicine a 1 di quelle classiche: perché?

**Soluzione.** Per vedere l'effetto in modo netto, togliamo al primo clone metà degli ambienti e confrontiamo la sua pendenza con quella ottenuta con tutti gli ambienti.

```r
fit_full <- m25$sample(data = lista, seed = 123)           # tutti i dati
fit_meno <- m25$sample(data = lista_ridotta, seed = 123)   # clone 1 solo in 3 ambienti
```

**Risultato sui dati reali** (`agricolae::plrv`, pendenza del primo clone)

| Dati del clone | Pendenza (1 + b) | Ampiezza intervallo 95% |
| --- | --- | --- |
| 6 ambienti | 0,78 (0,53 … 1,07) | 0,54 |
| 3 ambienti | 0,68 (0,15 … 1,19) | 1,04 |

**Commento.** Le pendenze sono `1 + b_g` con `b_g ~ N(0, tau_b)`: la gerarchia le attira verso 1 tanto più quanto meno informazione c'è sul genotipo e quanto più piccolo è `tau_b`. La stima classica, genotipo per genotipo, non ha questo freno e produce pendenze estreme per puro rumore. Con metà dei dati l'intervallo raddoppia e la stima resta comunque ancorata alla media.

@@27|Modelli spaziali
**Testo.** Aggiungi un effetto fisso per colonne pari e dispari e guarda se migliora il LOO.

**Soluzione.** `esercizi/stan/es27_pari_dispari.stan` aggiunge il dato `pari` (1 nelle colonne pari) e un coefficiente `effetto_pari`.

```r
lista$pari <- as.numeric(dat$col %% 2 == 0)
f_pari <- cmdstan_model("esercizi/stan/es27_pari_dispari.stan")$sample(data = lista, seed = 123)
loo::loo_compare(fit1$loo(), f_pari$loo())
```

**Risultato sui dati reali** (`agridat::gilmour.serpentine`)

| Modello | LOO (elpd) | Effetto colonne pari |
| --- | --- | --- |
| Spaziale (capitolo) | −1836,4 | — |
| Spaziale + pari/dispari | −1838,2 | +11 (−12 … +35) |

H² 0,73 in entrambi i casi.

**Commento.** Un effetto pari/dispari non emerge (l'intervallo, da −12 a +35, comprende lo zero) e il LOO peggiora leggermente. Il modello spaziale assorbe già le differenze tra colonne vicine. Ci sono anche alcuni Pareto k sopra 1: con 330 parcelle e molti parametri locali conviene confermare con `kfold`.

@@28|Risposta all'azoto con plateau
**Testo.** Raddoppia il prezzo dell'azoto: di quanto scende la dose ottimale? E la sua incertezza?

**Soluzione.** Il modello del capitolo riceve il rapporto prezzi `r` come dato; si rilancia con `r` doppio.

```r
f2 <- m27$sample(data = modifyList(lista, list(r = 2 * lista$r)), seed = 123, adapt_delta = 0.99)
f2$summary(c("EONR_kg", "EONR_nuovo_sito"))
```

**Risultato sui dati reali** (`agridat::hernandez.nitrogen`, kg N/ha)

| Sito | Prezzo del capitolo (r = 0,5) | Prezzo doppio (r = 1,0) |
| --- | --- | --- |
| 1 | 128 (99 … 160) | 120 (95 … 148) |
| 2 | 131 (102 … 169) | 120 (94 … 151) |
| 3 | 134 (106 … 167) | 123 (99 … 150) |
| 4 | 166 (135 … 205) | 153 (125 … 184) |
| 5 | 173 (134 … 249) | 160 (125 … 225) |
| Sito nuovo | 160 (55 … 386) | 148 (49 … 367) |

**Commento.** Raddoppiare il prezzo dell'azoto abbassa la dose ottimale solo di 8–13 kg/ha: con il quadratico-plateau la curva è ripida fino quasi al plateau, quindi la dose ottimale dipende poco dal prezzo. L'incertezza resta simile e, per un sito nuovo, enorme: la variabilità tra siti pesa molto più del prezzo. È un argomento forte per decidere la dose con dati del proprio sito.

@@29|Proporzioni continue: la regressione beta
**Testo.** Aggiungi l'interazione genotipo × ambiente come effetto casuale: la classifica cambia?

**Soluzione.** `esercizi/stan/es29_interazione.stan` aggiunge `matrix[G, E] z_ge` e una deviazione standard `s_ge`.

```r
fit_ge <- cmdstan_model("esercizi/stan/es29_interazione.stan")$sample(data = lista, seed = 123)
r0 <- colMeans(fit$draws("rango", format = "matrix"))      # capitolo 29
r1 <- colMeans(fit_ge$draws("rango", format = "matrix"))
cor(r0, r1, method = "spearman")
```

**Risultato sui dati reali** (`agridat::acorsi.grayleafspot`, 36 ibridi)

| | Senza G×E | Con G×E |
| --- | --- | --- |
| sd interazione `s_ge` (logit) | — | 0,67 (0,58 … 0,76) |
| Precisione `phi` | 12,7 | 34,9 |
| Primi cinque | G10, G15, G04, G11, G12 | G10, G15, G04, G11, G09 |
| Ampiezza media dell'intervallo del rango | 14 posizioni | 18 posizioni |

Correlazione tra le due classifiche: 0,98.

**Commento.** La classifica media quasi non cambia, ma l'interazione è forte: senza di essa la variabilità genotipo × ambiente finiva nel residuo (`phi` basso). Con l'interazione esplicita gli intervalli del rango si allargano: la resistenza di un ibrido dipende dall'ambiente, e dichiararlo rende la classifica più onesta.

@@30|Punteggi ordinali
**Testo.** Usa tutte le date del 1987 e aggiungi il tempo, con una velocità di peggioramento per genotipo.

**Soluzione.** `esercizi/stan/es30_tempo.stan`: per ogni genotipo un livello `u_g` e una velocità `v_g` (gerarchici), più un andamento medio per data.

```r
d87 <- subset(lee.potatoblight, year == 1987 & y >= 1)
giorni <- as.numeric(as.Date(d87$date) - min(as.Date(d87$date)))
fit <- cmdstan_model("esercizi/stan/es30_tempo.stan")$sample(
  data = list(N = nrow(d87), K = 9, G = nlevels(factor(d87$gen)), D = length(unique(d87$date)),
              y = d87$y, gen = as.integer(factor(d87$gen)), data_ril = as.integer(factor(d87$date)),
              t = (giorni - mean(giorni)) / sd(giorni)), seed = 123)
```

**Risultato sui dati reali** (`agridat::lee.potatoblight`, 1987). Variabilità tra genotipi nel livello: `s_u` = 4,7 (3,6 … 6,0); nella velocità di peggioramento: `s_v` = 2,2 (1,6 … 3,0), sulla scala logit. R-hat 1,02, nessuna divergenza.

**Commento.** I genotipi differiscono non solo nel livello di malattia ma anche nella velocità con cui la peronospora avanza: due genotipi con lo stesso punteggio a metà stagione possono finire in modo molto diverso. Attenzione al segno: il punteggio 9 indica una pianta sana, quindi `v_g` > 0 vuol dire che il genotipo peggiora più lentamente della media. Le `v_g` sono la misura di resistenza più utile per il miglioramento genetico.

@@31|Conteggi con molti zeri
**Testo.** Prova la binomiale negativa con gli effetti di blocco: è meglio della ZIP?

**Soluzione.** `esercizi/stan/es31_negbin.stan`.

```r
f_nb <- cmdstan_model("esercizi/stan/es31_negbin.stan")$sample(data = lista, seed = 123)
loo::loo_compare(fit_zip$loo(), f_nb$loo())
```

**Risultato sui dati reali** (`agridat::beall.webworms`)

| Modello | LOO (elpd) | Probabilità di zero prevista nei 4 trattamenti |
| --- | --- | --- |
| Poisson con zeri in eccesso | −1496,3 | 0,35 / 0,64 / 0,49 / 0,70 |
| Binomiale negativa | −1495,0 | 0,34 / 0,64 / 0,49 / 0,69 |

**Commento.** I due modelli prevedono allo stesso modo e riproducono gli stessi zeri. La binomiale negativa ha un significato biologico più naturale: le larve nascono da ovature deposte a gruppi e si spostano poco, quindi i conteggi sono aggregati, non “zeri strutturali” più Poisson. A parità di LOO si sceglie il modello con l'interpretazione più sensata.

@@32|Tempo alla germinazione
**Testo.** Con più lotti o temperature (`drc::germination`), rendi `p`, `t50` e `b` specifici per gruppo e confronta i `t50`.

**Soluzione.** `esercizi/stan/es32_gruppi.stan`: gli stessi conteggi per intervallo del capitolo 32, ma con un vettore di parametri per ogni gruppo specie × temperatura.

```r
germination$gruppo <- factor(paste(germination$species, germination$temp, sep = "_"))
aperto <- as.integer(is.infinite(germination$end))
fit <- cmdstan_model("esercizi/stan/es32_gruppi.stan")$sample(
  data = list(K = nrow(germination), Q = nlevels(germination$gruppo),
              gruppo = as.integer(germination$gruppo), inizio = germination$start,
              fine = ifelse(aperto == 1, 0, germination$end),
              conteggio = germination$germinated, aperto = aperto), seed = 123)
```

**Risultato sui dati reali** (giorni alla metà della germinazione, `t50`, e quota che germina, `p`)

| Specie | Temperatura (°C) | t50 | p |
| --- | --- | --- | --- |
| Fagiolo mungo | 10 / 16 | 5,3 / 3,1 | 0,96 / 0,95 |
| Riso | 16 / 22 / 28 / 34 / 40 | 7,7 / 5,0 / 4,0 / 3,6 / 3,5 | 0,50 / 0,56 / 0,86 / 0,82 / 0,41 |
| Frumento | 10 / 16 / 22 / 28 / 34 / 40 | 6,8 / 3,9 / 3,9 / 4,7 / 3,4 / 14 | 0,86 / 0,91 / 0,91 / 0,91 / 0,91 / 0,25 |

**Commento.** Il riso germina di più tra 28 e 34 °C; il frumento a 40 °C germina poco e lentamente, e i suoi parametri sono molto incerti (t50 da 8 a 45 giorni) perché pochi semi germinano. Un modello gerarchico sui gruppi, o una relazione continua con la temperatura, sarebbe il passo successivo.

@@33|AMMI bayesiano
**Testo.** Confronta la stabilità AMMI (`|pc1_gen|`) con la deviazione standard di stabilità `s_g` del capitolo 26: i due criteri danno la stessa classifica?

**Soluzione.**

```r
stab_ammi <- colMeans(fit32$draws("stabilita", format = "matrix"))
s_g <- colMeans(exp(fit25$draws("log_s", format = "matrix")))
cor(stab_ammi, s_g, method = "spearman")
```

**Risultato sui dati reali** (`agricolae::plrv`, 28 cloni). Correlazione di Spearman **0,27**. I cinque cloni più stabili secondo l'AMMI e secondo `s_g` ne hanno in comune solo due (402.7 e 364.21). Il clone 346.2 è tra i più stabili per `s_g` ma tra i meno stabili per l'AMMI; 319.20 è instabile per entrambi.

**Commento.** I due criteri misurano cose diverse. `s_g` (dopo Finlay-Wilkinson) misura gli scarti *attorno* alla retta di risposta all'ambiente; l'AMMI misura quanto il genotipo segue un andamento di interazione, che comprende anche una risposta lineare diversa dalla media. Un clone con pendenza ripida ma regolare (346.2) è stabile per il primo e instabile per il secondo. Prima di parlare di stabilità bisogna dichiarare quale.

@@34|Regressione congiunta con il clima
**Testo.** Usa la temperatura massima media di giugno–luglio al posto della pioggia: quale covariata spiega di più?

**Soluzione.**

```r
temp <- minnesota.barley.weather |> filter(mo %in% 6:7) |>
  group_by(site, year) |> summarise(x = mean(max), .groups = "drop")
# stessi passaggi del capitolo 34 con temp al posto di pioggia
```

**Risultato sui dati reali.**

| Covariata | Sensibilità media b0 (t/ha per sd) | Quota dell'effetto ambiente spiegata |
| --- | --- | --- |
| Pioggia maggio–luglio | +0,26 (0,08 … 0,43) | 0,15 (0,02 … 0,33) |
| Temperatura massima giugno–luglio | −0,07 (−0,26 … 0,13) | 0,03 (0,00 … 0,13) |

**Commento.** La pioggia spiega di più: la temperatura massima va nella direzione attesa (più caldo, meno resa) ma l'effetto non è distinguibile da zero. Le due covariate sono correlate (estati secche sono anche calde), quindi metterle insieme richiederebbe priors attente.

@@35|Alfa-lattice
**Testo.** Tratta anche le repliche come effetto casuale: cambia qualcosa per le medie delle varietà?

**Soluzione.** `esercizi/stan/es35_repliche_casuali.stan`: `beta_rep = s_r * z_r` con `s_r ~ normal(0, 0.5)`.

```r
f_rc <- cmdstan_model("esercizi/stan/es35_repliche_casuali.stan")$sample(
  data = c(lista, blocchi = 1), seed = 123)
```

**Risultato sui dati reali** (`agridat::john.alpha`)

| | Repliche fisse | Repliche casuali |
| --- | --- | --- |
| Differenza massima tra le medie delle 24 varietà | — | 0,03 t/ha |
| Prime cinque varietà | G01, G05, G15, G19, G21 | uguali |
| Ampiezza dell'intervallo di una differenza tra varietà | 1,13 t/ha | 1,10 t/ha |
| Ampiezza dell'intervallo di una media | 0,82 t/ha | 1,40 t/ha |

`s_r` = 0,44 (0,13 … 0,94).

**Commento.** Le medie e i confronti tra varietà non cambiano. Cambia l'incertezza delle medie assolute, che con repliche casuali include la variabilità tra repliche: è la domanda “quanto renderà G01 in una replica qualsiasi”, invece di “quanto rende in queste repliche”. Con 3 repliche `s_r` è stimato male, quindi la scelta va motivata.

@@36|Disegni aumentati
**Testo.** Stima le linee come effetti fissi indipendenti (senza gerarchia): come cambiano le linee in testa alla classifica e le loro probabilità di battere i testimoni?

**Soluzione.** `esercizi/stan/es36_fissi.stan`: ogni genotipo ha una media con prior vaga, senza `m0` e `s_g`.

```r
f_fix <- cmdstan_model("esercizi/stan/es36_fissi.stan")$sample(data = lista, seed = 123)
```

**Risultato sui dati reali** (`agridat::scott.augmented`, kg/ha)

| Linea | Resa gerarchica | P(batte i testimoni) | Resa con effetti fissi | P(batte i testimoni) |
| --- | --- | --- | --- | --- |
| Bert | 4323 | 0,66 | 4587 | 0,88 |
| Hark | 4168 | 0,49 | 4348 | 0,66 |
| BSR101 | 4078 | 0,36 | 4216 | 0,49 |
| Hodgson78 | 4052 | 0,32 | 4188 | 0,45 |
| Coles | 4020 | 0,28 | 4121 | 0,36 |

**Commento.** Senza gerarchia le linee in testa sembrano migliori e più sicure. È la “maledizione del vincitore”: una linea vista una sola volta e finita prima deve parte del suo vantaggio al caso. La gerarchia corregge questo ottimismo, ed è per questo che i programmi di selezione usano i BLUP.

@@37|Mitscherlich e lineare-plateau
**Testo.** Con il modello di Mitscherlich calcola la dose economicamente ottimale per ogni campo, con un rapporto prezzi di 5 kg di granella per kg di N.

**Soluzione.** La resa marginale per kg di N è (A − B)·c/100·e^(−c·x/100) (la dose nel modello è in centinaia di kg). Uguagliandola a 0,05 q/ha (5 kg di granella) si ottiene x = (100/c)·ln((A − B)·c/5), limitata tra 0 e la dose massima provata (335 kg/ha).

```r
dr <- fit_m$draws(c("A", "Bv", "c"), format = "matrix")
eonr <- sapply(1:10, function(f) {
  A <- dr[, sprintf("A[%d]", f)]; B <- dr[, sprintf("Bv[%d]", f)]; cc <- dr[, sprintf("c[%d]", f)]
  pmin(pmax(100 / cc * log(pmax((A - B) * cc / 5, 1e-9)), 0), 335)
})
posterior::summarise_draws(posterior::as_draws_matrix(eonr))
```

**Risultato sui dati reali** (`agridat::engelstad.nitro`, kg N/ha)

| Campo | Dose ottimale (Mitscherlich) | 95% della risposta | Inizio plateau (lineare-plateau) |
| --- | --- | --- | --- |
| Jackson 1962 | 177 (127 … 241) | 290 | 136 |
| Jackson 1963 | 250 (203 … 305) | 293 | 165 |
| Jackson 1964 | 266 (194 … 335) | 428 | 194 |
| Jackson 1965 | 231 (178 … 303) | 315 | 167 |
| Jackson 1966 | 183 (135 … 245) | 256 | 129 |
| Knoxville 1962 | 148 (97 … 201) | 183 | 89 |
| Knoxville 1963 | 175 (134 … 222) | 200 | 115 |
| Knoxville 1964 | 134 (90 … 181) | 218 | 104 |
| Knoxville 1965 | 30 (0 … 91) | 254 | 58 |
| Knoxville 1966 | 1 (0 … 19) | 298 | 48 |

**Commento.** Tenere conto dei prezzi abbassa molto la dose rispetto al 95% della risposta, e avvicina il Mitscherlich al lineare-plateau. A Knoxville nel 1966, dove l'azoto rende pochissimo, concimare non conviene affatto; nel 1965 la dose ottimale è bassa e incerta (30 kg/ha, da 0 a 91). Resta una differenza sistematica: il Mitscherlich consiglia dosi più alte perché la sua curva non si ferma mai.

@@38|Meta-analisi
**Testo.** Analisi di sensibilità: togli l'ambiente E6 e guarda quanto cambia `mu`.

**Soluzione.**

```r
s5 <- subset(stime, ambiente != "E6")
f5 <- m37$sample(data = list(K = nrow(s5), stima = s5$stima, se = s5$se),
                 seed = 123, adapt_delta = 0.99)
```

**Risultato sui dati reali** (vantaggio di G13 su G01, t/ha)

| Prove | mu | tau | P(mu > 0) |
| --- | --- | --- | --- |
| Tutte e 6 | 0,21 (0,00 … 0,44) | 0,22 | 0,97 |
| Senza E6 | 0,19 (−0,03 … 0,45) | 0,22 | 0,96 |

**Commento.** Togliere E6 (una delle prove con il vantaggio più alto) cambia poco: il risultato non dipende da una sola prova. Con poche prove conviene ripetere l'analisi togliendone una alla volta e riportare l'intervallo dei risultati.

@@39|Priors informative
**Testo.** Ripeti con la deviazione standard della prior moltiplicata per 1, 4 e 10: quale scelta si avvicina di più al risultato con tutti i dati del 2001?

**Soluzione.**

```r
for (k in c(1, 2, 4, 10)) {
  info <- list(a_media = mean(dr99$a_c), a_sd = k * sd(dr99$a_c),
               b_media = mean(dr99$b),   b_sd = k * sd(dr99$b))
  f <- m38$sample(data = c(dati01, info), seed = 123, refresh = 0)
  print(f$summary(c("b", "p_conviene")))
}
```

**Risultato sui dati reali** (pendenza nel 2001, q/ha per kg N)

| Prior | Pendenza | P(guadagno > 5 q/ha) |
| --- | --- | --- |
| sd × 1 | 0,070 (0,061 … 0,079) | 1,00 |
| sd × 2 | 0,069 (0,051 … 0,087) | 0,98 |
| sd × 4 | 0,068 (0,034 … 0,102) | 0,85 |
| sd × 10 | 0,057 (−0,015 … 0,133) | 0,57 |
| vaga | 0,021 (−0,13 … 0,17) | 0,35 |
| **tutti i dati 2001** | **0,049 (0,019 … 0,079)** | **0,49** |

**Commento.** Con sd × 1, 2 e 4 il piccolo campione del 2001 non riesce a spostare la stima dal 1999. Con sd × 10 la stima scende verso il valore vero del 2001 e la probabilità di convenienza (0,57) è vicina a quella con tutti i dati. La prior vaga, invece, lascia troppo spazio al rumore dei 68 punti. La lezione: la prior informativa va allargata in proporzione a quanto gli anni possono differire, e il modo più solido per stimarlo è un modello gerarchico su più anni.

@@40|Numerosità campionaria
**Testo.** Ripeti per una differenza di 0,5 t/ha: quante parcelle per varietà servono per un'assurance di almeno 0,8?

**Soluzione.** La funzione `assurance_t()` del capitolo con `delta = 0.5`.

```r
sapply(c(3, 4, 6, 8), function(r) assurance_t(r, sigma = 0.31, delta = 0.5, nsim = 20000))
```

**Risultato** (20 000 esperimenti simulati per numerosità)

| Parcelle per varietà | Assurance |
| --- | --- |
| 3 | 0,50 |
| 4 | 0,64 |
| 6 | **0,83** |
| 8 | 0,92 |

**Commento.** Servono 6 parcelle per varietà. Per una differenza di 0,3 t/ha (capitolo 40) neppure 12 bastavano: la numerosità cresce circa con il quadrato dell'inverso della differenza da riconoscere, quindi dimezzare la differenza quadruplica le repliche.
