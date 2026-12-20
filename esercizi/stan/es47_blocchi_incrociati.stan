// Esercizio 47 (aggiuntivo) - Come stan/47_dose_variabile.stan, ma con i blocchi trattati come incrociati:
// resa = a_z + b_z * n - g_z * n^2 + blocco, con n = N / 100 (kg/ha / 100).
// un solo effetto per il blocco 1, 2, 3, 4 comune a tutte le zone (errore se i blocchi sono annidati).
// Serve solo per il confronto: il disegno ha 16 blocchi distinti, 4 per zona.
data {
  int<lower=1> N;
  int<lower=2> Z;                                 // zone
  int<lower=2> B;                                 // blocchi (trattati come comuni alle zone)
  array[N] int<lower=1, upper=Z> zona;
  array[N] int<lower=1, upper=B> blocco;
  vector<lower=0>[N] n100;                        // dose di N / 100
  vector[N] y;                                    // resa, t/ha
}
parameters {
  real a_mu;
  real b_mu;
  real<lower=0> g_mu;
  real<lower=0> tau_a;
  real<lower=0> tau_b;
  real<lower=0> tau_g;
  vector[Z] z_a;
  vector[Z] z_b;
  vector[Z] z_g;
  real<lower=0> tau_blocco;
  sum_to_zero_vector[B] z_blocco;
  real<lower=0> sigma;
}
transformed parameters {
  vector[Z] a = a_mu + tau_a * z_a;               // resa a dose zero, t/ha
  vector[Z] b = b_mu + tau_b * z_b;               // pendenza iniziale
  vector[Z] g = g_mu * exp(tau_g * z_g);          // curvatura, positiva
  vector[B] u_blocco = tau_blocco * z_blocco;     // stesso effetto in tutte le zone
}
model {
  vector[N] m;
  for (i in 1:N)
    m[i] = a[zona[i]] + b[zona[i]] * n100[i] - g[zona[i]] * square(n100[i])
           + u_blocco[blocco[i]];
  a_mu ~ normal(5, 2);
  b_mu ~ normal(1.7, 0.7);
  g_mu ~ normal(0.65, 0.3);
  tau_a ~ normal(0, 0.8);
  tau_b ~ normal(0, 0.5);
  tau_g ~ normal(0, 0.3);
  z_a ~ std_normal();
  z_b ~ std_normal();
  z_g ~ std_normal();
  tau_blocco ~ normal(0, 0.3);
  z_blocco ~ std_normal();
  sigma ~ normal(0, 0.4);
  y ~ normal(m, sigma);
}
generated quantities {
  // dose di massima resa per zona (kg/ha), limitata alle dosi provate 0-200
  vector[Z] n_max_resa;
  vector[N] log_lik;
  for (z in 1:Z) n_max_resa[z] = fmin(200, fmax(0, 100 * b[z] / (2 * g[z])));
  for (i in 1:N)
    log_lik[i] = normal_lpdf(y[i] | a[zona[i]] + b[zona[i]] * n100[i]
                                    - g[zona[i]] * square(n100[i])
                                    + u_blocco[blocco[i]], sigma);
}
