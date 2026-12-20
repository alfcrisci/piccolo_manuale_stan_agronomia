// Capitolo 11 - Intercette e pendenze casuali correlate (agridat::engelstad.nitro)
// y = (a + u_a[f]) + (b + u_b[f]) * x + e,   (u_a, u_b) ~ Normale multivariata
data {
  int<lower=1> N;
  int<lower=2> F;                          // luoghi x anni
  array[N] int<lower=1, upper=F> campo;
  vector[N] x;                             // dose di azoto in centinaia di kg/ha
  vector[N] y;                             // resa (q/ha)
}
parameters {
  real a;                                  // intercetta media
  real b;                                  // pendenza media
  vector<lower=0>[2] tau;                  // sd di intercette e pendenze
  cholesky_factor_corr[2] L;               // correlazione (fattore di Cholesky)
  matrix[2, F] z;                          // effetti standardizzati
  real<lower=0> sigma;
}
transformed parameters {
  matrix[F, 2] u = (diag_pre_multiply(tau, L) * z)';   // non centrata
}
model {
  a ~ normal(50, 30);
  b ~ normal(0, 30);                       // q/ha per 100 kg di N
  tau ~ normal(0, 20);
  L ~ lkj_corr_cholesky(2);
  to_vector(z) ~ std_normal();
  sigma ~ exponential(0.2);
  y ~ normal(a + u[campo, 1] + (b + u[campo, 2]) .* x, sigma);
}
generated quantities {
  real rho = multiply_lower_tri_self_transpose(L)[1, 2];  // correlazione intercetta-pendenza
  vector[F] pendenza_campo = b + u[, 2];
}
