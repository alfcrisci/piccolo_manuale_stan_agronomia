// Capitolo 13a - Conteggi di insetti: modello di Poisson (datasets::InsectSprays)
data {
  int<lower=1> N;
  int<lower=2> J;                          // insetticidi
  array[N] int<lower=1, upper=J> g;
  array[N] int<lower=0> y;                 // insetti per parcella
}
parameters {
  vector[J] log_lambda;
}
model {
  log_lambda ~ normal(2, 2);
  y ~ poisson_log(log_lambda[g]);
}
generated quantities {
  vector[J] lambda = exp(log_lambda);
  array[N] int y_rep = poisson_log_rng(log_lambda[g]);
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = poisson_log_lpmf(y[i] | log_lambda[g[i]]);
}
