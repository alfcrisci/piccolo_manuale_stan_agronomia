// Capitolo 43 - Riferimento MAR: si analizzano solo le parcelle raccolte.
// Equivale al modello di selezione con gamma1 = 0 (la perdita non dipende dalla resa).
data {
  int<lower=1> N;                              // parcelle raccolte
  int<lower=1> B;
  int<lower=1> K;
  array[N] int<lower=1, upper=K> tratt;
  array[N] int<lower=1, upper=B> blocco;
  vector[N] resa;
}
parameters {
  vector[K] mu;
  real<lower=0> sigma;
  real<lower=0> s_blocco;
  vector[B] z_blocco;
}
transformed parameters {
  vector[B] u_blocco = s_blocco * z_blocco;
}
model {
  mu ~ normal(6, 1.5);
  sigma ~ exponential(2);
  s_blocco ~ normal(0, 0.5);
  z_blocco ~ std_normal();
  resa ~ normal(mu[tratt] + u_blocco[blocco], sigma);
}
generated quantities {
  real VR_FR = mu[2] - mu[1];
  real ZR_FR = mu[3] - mu[1];
  vector[N] log_lik;
  for (n in 1:N)
    log_lik[n] = normal_lpdf(resa[n] | mu[tratt[n]] + u_blocco[blocco[n]], sigma);
}
