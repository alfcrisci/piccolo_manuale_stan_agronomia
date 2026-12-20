// Esercizio 31 - Binomiale negativa con blocchi casuali, con log_lik (da confrontare con la ZIP)
data {
  int<lower=1> N;
  int<lower=2> J;
  int<lower=2> B;
  array[N] int<lower=1, upper=J> trt;
  array[N] int<lower=1, upper=B> blk;
  array[N] int<lower=0> y;
}
parameters {
  vector[J] log_lambda;
  vector[B] z_b;
  real<lower=0> s_b;
  real<lower=0> phi;
}
transformed parameters {
  vector[N] eta = log_lambda[trt] + s_b * z_b[blk];
}
model {
  log_lambda ~ normal(0, 2);
  z_b ~ std_normal();
  s_b ~ normal(0, 0.5);
  phi ~ exponential(0.5);
  y ~ neg_binomial_2_log(eta, phi);
}
generated quantities {
  vector[J] p_zero;
  for (j in 1:J) p_zero[j] = exp(neg_binomial_2_log_lpmf(0 | log_lambda[j], phi));
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = neg_binomial_2_log_lpmf(y[i] | eta[i], phi);
}
