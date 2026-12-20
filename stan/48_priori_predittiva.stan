// Capitolo 48 - Predittiva a priori della media di N differenze appaiate
// Si esegue con fixed_param = TRUE: niente dati osservati, solo simulazione dalle priors.
data {
  int<lower=2> N;
  real m1;
  real<lower=0> s1;
  real<lower=0, upper=1> peso;
  real m2;
  real<lower=0> s2;
  real<lower=0> scala_sigma;
}
generated quantities {
  real delta = bernoulli_rng(peso) ? normal_rng(m1, s1) : normal_rng(m2, s2);
  real sigma_d = abs(normal_rng(0, scala_sigma));
  real media_rep = mean(to_vector(normal_rng(rep_vector(delta, N), sigma_d)));
}
