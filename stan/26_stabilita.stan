// Capitolo 26 - Stabilita' genotipo x ambiente: regressione di Finlay-Wilkinson bayesiana
// con una varianza di stabilita' per ogni genotipo (in stile Shukla)
// y[g, e] = a_g + (1 + b_g) * h_e + d_ge,   d_ge ~ N(0, s_g)
data {
  int<lower=1> N;                          // medie genotipo x ambiente
  int<lower=2> G;
  int<lower=2> E;
  array[N] int<lower=1, upper=G> gen;
  array[N] int<lower=1, upper=E> amb;
  vector[N] y;
}
parameters {
  vector[G] a;                             // media del genotipo nell'ambiente medio
  sum_to_zero_vector[E] h;                 // indice ambientale (stimato, non calcolato prima)
  sum_to_zero_vector[G] b;                 // scarto della pendenza da 1
  real<lower=0> tau_b;
  vector[G] log_s;                         // log della deviazione standard di stabilita'
  real mu_s;
  real<lower=0> tau_s;
}
model {
  a ~ normal(30, 20);
  h ~ normal(0, 20);
  b ~ normal(0, tau_b);
  tau_b ~ normal(0, 0.5);
  mu_s ~ normal(log(5), 1);
  tau_s ~ normal(0, 0.5);
  log_s ~ normal(mu_s, tau_s);
  y ~ normal(a[gen] + (1 + b[gen]) .* h[amb], exp(log_s[gen]));
}
generated quantities {
  vector[G] pendenza = 1 + b;              // > 1: risponde piu' della media agli ambienti buoni
  vector[G] s = exp(log_s);                // piccola = genotipo stabile
  array[G] int piu_reattivo;
  for (g in 1:G) piu_reattivo[g] = pendenza[g] > 1;
}
