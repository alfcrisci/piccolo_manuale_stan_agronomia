// Esercizio 45 - Come il capitolo 45, con kernel Matern 3/2 al posto dell'esponenziale:
//   K[i,j] = eta^2 * (1 + sqrt(3) d / rho) * exp(-sqrt(3) d / rho)
data {
  int<lower=2> N;
  array[N] vector[2] coord;          // coordinate, m
  vector[N] y;                       // SOC misurato, g/kg
}
parameters {
  real mu;
  real<lower=0> eta;
  real<lower=0> rho;
  real<lower=0> sigma;
}
model {
  matrix[N, N] K = add_diag(gp_matern32_cov(coord, eta, rho), square(sigma));
  mu ~ normal(17, 5);
  eta ~ normal(0, 2);
  rho ~ inv_gamma(3.58, 374.7);      // stessa prior del capitolo
  sigma ~ normal(0, 1);
  y ~ multi_normal_cholesky(rep_vector(mu, N), cholesky_decompose(K));
}
