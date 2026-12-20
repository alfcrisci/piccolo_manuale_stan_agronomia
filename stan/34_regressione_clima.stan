// Capitolo 34 - Regressione congiunta con una covariata climatica (agridat::minnesota.barley)
// y_ge = mu_g + u_e + beta_g * x_e + e :  ogni genotipo ha la sua sensibilita' beta_g al clima
data {
  int<lower=1> N;
  int<lower=2> G;
  int<lower=2> E;                          // ambienti = localita' x anno
  array[N] int<lower=1, upper=G> gen;
  array[N] int<lower=1, upper=E> amb;
  vector[E] x;                             // covariata climatica standardizzata
  vector[N] y;                             // resa (t/ha)
}
parameters {
  vector[G] mu;
  sum_to_zero_vector[E] z_e;               // a somma zero: separa le medie dei genotipi dagli ambienti
  real<lower=0> s_e;                       // ambiente non spiegato dal clima
  real b0;                                 // sensibilita' media
  vector[G] z_b;
  real<lower=0> tau_b;                     // quanto differiscono le sensibilita'
  real<lower=0> sigma;
}
transformed parameters {
  vector[E] u_e = s_e * z_e;
  vector[G] beta = b0 + tau_b * z_b;
}
model {
  mu ~ normal(2, 2);
  z_e ~ std_normal();
  s_e ~ normal(0, 1);
  b0 ~ normal(0, 1);
  z_b ~ std_normal();
  tau_b ~ normal(0, 0.3);
  sigma ~ exponential(2);
  y ~ normal(mu[gen] + u_e[amb] + beta[gen] .* x[amb], sigma);
}
generated quantities {
  array[G] int sensibile_negativa;         // 1 se la resa cala all'aumentare della covariata
  for (g in 1:G) sensibile_negativa[g] = beta[g] < 0;
  real quota_clima = square(b0) / (square(b0) + square(s_e));   // parte dell'effetto ambiente legata al clima
}
