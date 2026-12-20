// Capitolo 47 - Curve di risposta all'azoto quadratiche per zona, gerarchiche.
// resa = a_z + b_z * n - g_z * n^2 + blocco, con n = N / 100 (kg/ha / 100).
// I blocchi sono annidati nelle zone: 4 blocchi per zona, a somma zero entro zona,
// cosi' non si confondono con l'intercetta di zona.
data {
  int<lower=1> N;
  int<lower=2> Z;                                 // zone
  int<lower=2> B;                                 // blocchi per zona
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
  array[Z] sum_to_zero_vector[B] z_blocco;
  real<lower=0> sigma;
}
transformed parameters {
  vector[Z] a = a_mu + tau_a * z_a;               // resa a dose zero, t/ha
  vector[Z] b = b_mu + tau_b * z_b;               // pendenza iniziale
  vector[Z] g = g_mu * exp(tau_g * z_g);          // curvatura, positiva
  matrix[Z, B] u_blocco;
  for (z in 1:Z) u_blocco[z] = tau_blocco * z_blocco[z]';
}
model {
  vector[N] m;
  for (i in 1:N)
    m[i] = a[zona[i]] + b[zona[i]] * n100[i] - g[zona[i]] * square(n100[i])
           + u_blocco[zona[i], blocco[i]];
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
  for (z in 1:Z) z_blocco[z] ~ std_normal();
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
                                    + u_blocco[zona[i], blocco[i]], sigma);
}
