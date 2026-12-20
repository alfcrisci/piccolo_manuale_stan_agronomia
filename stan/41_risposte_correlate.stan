// Capitolo 41 - Due risposte insieme: resa (t/ha) e proteina (%) del frumento duro.
// Blocchi randomizzati; normale bivariata con correlazione residua (LKJ su Cholesky).
data {
  int<lower=1> N;                            // parcelle
  int<lower=2> K;                            // trattamenti (1 = FR, 2 = VR, 3 = ZR)
  int<lower=2> B;                            // blocchi
  array[N] vector[2] y;                      // (resa, proteina) di ogni parcella
  array[N] int<lower=1, upper=K> tratt;
  array[N] int<lower=1, upper=B> blocco;
  real soglia_resa;                          // perdita di resa tollerata (t/ha), es. -0.20
  real soglia_proteina;                      // guadagno minimo di proteina (punti %), es. 0
}
parameters {
  array[K] vector[2] mu;                     // medie (resa, proteina) dei trattamenti
  vector<lower=0>[2] sigma;                  // sd residue
  cholesky_factor_corr[2] L_Omega;           // fattore di Cholesky della correlazione residua
  vector<lower=0>[2] tau;                    // sd dei blocchi, una per risposta
  matrix[2, B] z;                            // effetti di blocco standardizzati
}
transformed parameters {
  matrix[2, B] u = diag_pre_multiply(tau, z);          // non centrata
  matrix[2, 2] L_Sigma = diag_pre_multiply(sigma, L_Omega);
}
model {
  for (k in 1:K) {
    mu[k][1] ~ normal(6, 1.5);               // resa, t/ha
    mu[k][2] ~ normal(13, 3);                // proteina, %
  }
  sigma ~ exponential(1.5);
  tau ~ normal(0, 0.5);
  to_vector(z) ~ std_normal();
  L_Omega ~ lkj_corr_cholesky(2);            // favorisce di poco correlazioni vicine a 0
  for (n in 1:N)
    y[n] ~ multi_normal_cholesky(mu[tratt[n]] + u[, blocco[n]], L_Sigma);
}
generated quantities {
  real rho_res = multiply_lower_tri_self_transpose(L_Omega)[1, 2];
  vector[2] delta = mu[2] - mu[1];           // VR - FR: (resa, proteina)
  int successo = delta[1] > soglia_resa && delta[2] > soglia_proteina;
  // una parcella nuova di VR, in un blocco nuovo: (resa, proteina)
  vector[2] u_nuovo = tau .* to_vector(normal_rng(rep_vector(0, 2), 1));
  vector[2] y_nuova_VR = multi_normal_cholesky_rng(mu[2] + u_nuovo, L_Sigma);
  vector[N] log_lik;
  for (n in 1:N)
    log_lik[n] = multi_normal_cholesky_lpdf(y[n] | mu[tratt[n]] + u[, blocco[n]], L_Sigma);
}
