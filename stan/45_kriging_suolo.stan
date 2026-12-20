// Capitolo 45 - Mappare il carbonio organico del suolo (SOC) con un processo gaussiano.
// Forma marginale: il campo latente e' integrato analiticamente,
//   y ~ MVN(mu, K + sigma^2 I),   K[i,j] = eta^2 * exp(-d_ij / rho)   (kernel esponenziale).
// Le predizioni nei punti non campionati si calcolano in R, per ogni draw di (mu, eta, rho, sigma).
data {
  int<lower=2> N;
  array[N] vector[2] coord;          // coordinate dei punti campionati, m
  vector[N] y;                       // SOC misurato, g/kg
}
parameters {
  real mu;                           // livello medio del campo, g/kg
  real<lower=0> eta;                 // deviazione standard della componente spaziale, g/kg
  real<lower=0> rho;                 // scala di correlazione, m
  real<lower=0> sigma;               // errore di laboratorio + micro-variabilita', g/kg
}
model {
  matrix[N, N] K = add_diag(gp_exponential_cov(coord, eta, rho), square(sigma));
  mu ~ normal(17, 5);
  eta ~ normal(0, 2);
  // prior calibrata sulle distanze del campo (da 40 a 576 m):
  // P(rho < 40 m) = P(rho > 576 m) = 0,01
  rho ~ inv_gamma(3.58, 374.7);
  sigma ~ normal(0, 1);
  y ~ multi_normal_cholesky(rep_vector(mu, N), cholesky_decompose(K));
}
generated quantities {
  // con il kernel esponenziale i dati identificano bene questo rapporto, non eta e rho separati
  real eta2_su_rho = square(eta) / rho;
}
