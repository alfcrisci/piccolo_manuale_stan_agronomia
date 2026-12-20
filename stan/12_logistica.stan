// Capitolo 12 - Regressione logistica binomiale (agridat::crowder.seeds)
// y_i ~ Binomiale(n_i, inv_logit(alpha + X_i * beta))
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;                          // colonne: variabili 0/1 o covariate
  array[N] int<lower=0> n;
  array[N] int<lower=0> y;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  alpha ~ normal(0, 2.5);                  // scala logit
  beta ~ normal(0, 1);
  y ~ binomial_logit(n, alpha + X * beta);
}
generated quantities {
  vector[K] odds_ratio = exp(beta);
  real p_base = inv_logit(alpha);          // tutte le colonne di X a zero
}
