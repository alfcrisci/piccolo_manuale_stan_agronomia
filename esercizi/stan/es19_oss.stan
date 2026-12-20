// Esercizio 19 - Quadrato latino con conteggi: con (oss = 1) o senza (oss = 0) effetto di osservazione, con log_lik
data {
  int<lower=1> N;
  int<lower=2> J;
  int<lower=2> R;
  int<lower=2> C;
  array[N] int<lower=1, upper=J> g;
  array[N] int<lower=1, upper=R> riga;
  array[N] int<lower=1, upper=C> colonna;
  array[N] int<lower=0> y;
  int<lower=0, upper=1> oss;
}
parameters {
  vector[J] log_lambda;
  vector[R] z_r;
  vector[C] z_c;
  vector[N] z_e;
  real<lower=0> sigma_r;
  real<lower=0> sigma_c;
  real<lower=0> sigma_e;
}
transformed parameters {
  vector[N] eta = log_lambda[g] + sigma_r * z_r[riga] + sigma_c * z_c[colonna] + (oss ? sigma_e * z_e : rep_vector(0, N));
}
model {
  log_lambda ~ normal(1, 1.5);
  z_r ~ std_normal();
  z_c ~ std_normal();
  z_e ~ std_normal();
  sigma_r ~ normal(0, 0.5);
  sigma_c ~ normal(0, 0.5);
  sigma_e ~ normal(0, 0.5);
  y ~ poisson_log(eta);
}
generated quantities {
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = poisson_log_lpmf(y[i] | eta[i]);
}
