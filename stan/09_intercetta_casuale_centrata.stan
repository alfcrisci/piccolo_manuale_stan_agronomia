// Capitolo 9a - Blocchi come effetto casuale, parametrizzazione CENTRATA (agridat::omer.sorghum)
data {
  int<lower=1> N;
  int<lower=2> J;
  int<lower=2> B;
  array[N] int<lower=1, upper=J> g;
  array[N] int<lower=1, upper=B> blk;
  vector[N] y;
}
parameters {
  vector[J] mu;
  vector[B] u;                     // effetti di blocco
  real<lower=0> sigma_b;
  real<lower=0> sigma;
}
model {
  mu ~ normal(5, 5);
  u ~ normal(0, sigma_b);          // centrata: u dipende direttamente da sigma_b
  sigma_b ~ normal(0, 0.5);        // half-normal: sd tra blocchi quasi certamente < 1 t/ha
  sigma ~ exponential(1);
  y ~ normal(mu[g] + u[blk], sigma);
}
