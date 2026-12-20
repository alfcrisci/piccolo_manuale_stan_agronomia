// Esercizio 20 - Dose-risposta mista con due erbicidi: ED50 e asintoto medi per erbicida,
// variabilita' tra saggi (tau) comune ai due erbicidi (drc::spinach, 5 curve)
data {
  int<lower=1> N;
  int<lower=2> E;                          // saggi
  int<lower=2> H;                          // erbicidi
  array[E] int<lower=1, upper=H> erb_saggio;
  array[N] int<lower=1, upper=E> esp;
  vector<lower=0>[N] dose;
  vector[N] y;
}
parameters {
  vector<lower=0>[H] b;
  real<lower=0> c;
  vector[H] log_e0;
  vector<lower=0>[H] d0;
  real<lower=0> tau_e;
  real<lower=0> tau_d;
  vector[E] z_e;
  vector[E] z_d;
  real<lower=0> sigma;
}
transformed parameters {
  vector[E] e_esp = exp(log_e0[erb_saggio] + tau_e * z_e);
  vector[E] d_esp = d0[erb_saggio] + tau_d * z_d;
}
model {
  vector[N] f;
  for (i in 1:N) {
    int k = esp[i];
    f[i] = c + (d_esp[k] - c) / (1 + pow(dose[i] / e_esp[k], b[erb_saggio[k]]));
  }
  b ~ lognormal(0, 1);
  c ~ normal(0, 0.5);
  log_e0 ~ normal(log(20), 2);
  d0 ~ normal(1.5, 1);
  tau_e ~ normal(0, 0.5);
  tau_d ~ normal(0, 0.5);
  z_e ~ std_normal();
  z_d ~ std_normal();
  sigma ~ exponential(5);
  y ~ normal(f, sigma);
}
generated quantities {
  vector[H] ED50_medio = exp(log_e0);
  real rapporto_ED50 = ED50_medio[1] / ED50_medio[2];
}
