// Esercizio 16b - Trend lineare con errori indipendenti (capitolo 4 applicato alla serie), con log_lik
data {
  int<lower=3> T;
  vector[T] anno;
  vector[T] y;
}
transformed data {
  vector[T] tc = anno - mean(anno);
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  a ~ normal(5, 5);
  b ~ normal(0, 0.2);
  sigma ~ exponential(1);
  y ~ normal(a + b * tc, sigma);
}
generated quantities {
  vector[T] log_lik;
  for (t in 1:T) log_lik[t] = normal_lpdf(y[t] | a + b * tc[t], sigma);
}
