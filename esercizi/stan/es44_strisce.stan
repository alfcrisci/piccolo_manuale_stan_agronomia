// Esercizio 44 - Prove on-farm a strisce: la striscia e' l'unita' sperimentale.
// FR = riferimento; effetti di VR e ZR; blocco fisso (somma zero), striscia casuale;
// covariate in X (anche zero colonne).
data {
  int<lower=1> N;                              // segmenti
  int<lower=1> S;                              // strisce
  int<lower=2> B;                              // blocchi
  array[N] int<lower=1, upper=S> striscia;
  array[N] int<lower=1, upper=B> blocco;
  array[N] int<lower=1, upper=3> tratt;        // 1 = FR, 2 = VR, 3 = ZR
  int<lower=0> P;
  matrix[N, P] X;                              // covariate centrate
  vector[N] resa;
}
parameters {
  real alpha;
  vector[2] effetto;                           // VR - FR, ZR - FR
  vector[P] beta;
  sum_to_zero_vector[B] b_blocco;
  real<lower=0> sigma;
  real<lower=0> s_striscia;
  vector[S] z_striscia;
}
model {
  vector[3] t = [0, effetto[1], effetto[2]]';
  alpha ~ normal(5.5, 1.5);
  effetto ~ normal(0, 0.6);
  beta ~ normal(0, 1);
  b_blocco ~ normal(0, 1);
  sigma ~ normal(0, 0.8);
  s_striscia ~ normal(0, 0.5);
  z_striscia ~ std_normal();
  resa ~ normal(alpha + t[tratt] + X * beta + b_blocco[blocco]
                + s_striscia * z_striscia[striscia], sigma);
}
generated quantities {
  real VR_FR = effetto[1];
  real ZR_FR = effetto[2];
}
