// Capitolo 20 - Dose-risposta log-logistica mista: ED50 e asintoto che variano tra curve
// (drc::spinach, bentazone: 3 saggi indipendenti)
// f(x) = c + (d_e - c) / (1 + (x / ED50_e)^b)     (modello LL.4 con c comune)
data {
  int<lower=1> N;
  int<lower=2> E;                          // saggi (curve)
  array[N] int<lower=1, upper=E> esp;
  vector<lower=0>[N] dose;
  vector[N] y;
}
parameters {
  real<lower=0> b;                         // pendenza comune
  real<lower=0> c;                         // asintoto inferiore comune
  real log_e0;                             // log ED50 medio
  real<lower=0> d0;                        // asintoto superiore medio
  real<lower=0> tau_e;                     // variabilita' del log ED50 tra saggi
  real<lower=0> tau_d;                     // variabilita' dell'asintoto
  vector[E] z_e;
  vector[E] z_d;
  real<lower=0> sigma;
}
transformed parameters {
  vector[E] e_esp = exp(log_e0 + tau_e * z_e);
  vector[E] d_esp = d0 + tau_d * z_d;
}
model {
  vector[N] f;
  for (i in 1:N)
    f[i] = c + (d_esp[esp[i]] - c) / (1 + pow(dose[i] / e_esp[esp[i]], b));
  b ~ lognormal(0, 1);
  c ~ normal(0, 0.5);
  log_e0 ~ normal(log(20), 1.5);
  d0 ~ normal(1.5, 1);
  tau_e ~ normal(0, 0.5);
  tau_d ~ normal(0, 0.5);
  z_e ~ std_normal();
  z_d ~ std_normal();
  sigma ~ exponential(5);
  y ~ normal(f, sigma);
}
generated quantities {
  real ED50_medio = exp(log_e0);
  real ED50_nuovo = exp(log_e0 + tau_e * normal_rng(0, 1));   // ED50 atteso in un nuovo saggio
}
