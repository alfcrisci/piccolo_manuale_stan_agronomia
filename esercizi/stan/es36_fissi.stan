// Esercizio 36 - Disegno aumentato SENZA shrinkage: genotipi come effetti fissi indipendenti.
// Capitolo 36 - Disegno aumentato: testimoni ripetuti e nuove linee non replicate (agridat::scott.augmented)
// y = g_gen + u_blocco + e ;  genotipi con priors vaghe indipendenti ;  l'errore e' stimato dai testimoni
data {
  int<lower=1> N;
  int<lower=2> G;
  int<lower=2> B;
  array[N] int<lower=1, upper=G> gen;
  array[N] int<lower=1, upper=B> blk;
  array[G] int<lower=0, upper=1> testimone;
  vector[N] y;                             // resa (kg/ha)
}
transformed data {
  real m = mean(y);
  real s = sd(y);
  vector[N] z = (y - m) / s;               // risposta standardizzata
}
parameters {
  vector[G] z_g;
  vector[B] z_b;
  real<lower=0> s_b;                       // variabilita' tra blocchi
  real<lower=0> sigma;
}
transformed parameters {
  vector[G] g = 2 * z_g;                   // prior vaga e indipendente per ogni genotipo
  vector[B] u_b = s_b * z_b;
}
model {
  z_g ~ std_normal();
  z_b ~ std_normal();
  s_b ~ normal(0, 0.5);
  sigma ~ normal(0, 1);
  z ~ normal(g[gen] + u_b[blk], sigma);
}
generated quantities {
  vector[G] resa = m + s * g;              // valore del genotipo in kg/ha, blocco medio
  real migliore_testimone;
  array[G] int batte_testimoni;            // 1 se supera il miglior testimone
  {
    real best = negative_infinity();
    for (k in 1:G) if (testimone[k] == 1 && resa[k] > best) best = resa[k];
    migliore_testimone = best;
    for (k in 1:G) batte_testimoni[k] = resa[k] > best;
  }
}
