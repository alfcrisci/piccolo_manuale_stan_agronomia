// Capitolo 13b - Conteggi di insetti: binomiale negativa (sovradispersione) (datasets::InsectSprays)
// Var(y) = lambda + lambda^2 / phi
data {
  int<lower=1> N;
  int<lower=2> J;                          // insetticidi
  array[N] int<lower=1, upper=J> g;
  array[N] int<lower=0> y;
}
parameters {
  vector[J] log_lambda;
  real<lower=0> phi;                       // parametro di dispersione
}
model {
  log_lambda ~ normal(2, 2);
  phi ~ exponential(0.1);
  y ~ neg_binomial_2_log(log_lambda[g], phi);
}
generated quantities {
  vector[J] lambda = exp(log_lambda);
  vector[J - 1] rapporto_vs_1 = lambda[2:J] / lambda[1];   // effetto moltiplicativo
  array[N] int y_rep = neg_binomial_2_log_rng(log_lambda[g], phi);
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = neg_binomial_2_log_lpmf(y[i] | log_lambda[g[i]], phi);
}
