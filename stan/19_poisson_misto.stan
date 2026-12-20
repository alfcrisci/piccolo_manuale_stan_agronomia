// Capitolo 19 - Poisson misto: quadrato latino con righe e colonne casuali e
// sovradispersione a livello di osservazione (agridat::cochran.wireworms)
// y_i ~ Poisson(exp(log_lambda[g_i] + u_riga + u_colonna + e_i))
data {
  int<lower=1> N;
  int<lower=2> J;                          // trattamenti (fumiganti)
  int<lower=2> R;                          // righe
  int<lower=2> C;                          // colonne
  array[N] int<lower=1, upper=J> g;
  array[N] int<lower=1, upper=R> riga;
  array[N] int<lower=1, upper=C> colonna;
  array[N] int<lower=0> y;
}
parameters {
  vector[J] log_lambda;
  vector[R] z_r;
  vector[C] z_c;
  vector[N] z_e;
  real<lower=0> sigma_r;
  real<lower=0> sigma_c;
  real<lower=0> sigma_e;                   // sovradispersione (effetto di osservazione)
}
transformed parameters {
  vector[R] u_r = sigma_r * z_r;
  vector[C] u_c = sigma_c * z_c;
  vector[N] e = sigma_e * z_e;
}
model {
  log_lambda ~ normal(1, 1.5);
  z_r ~ std_normal();
  z_c ~ std_normal();
  z_e ~ std_normal();
  sigma_r ~ normal(0, 0.5);
  sigma_c ~ normal(0, 0.5);
  sigma_e ~ normal(0, 0.5);
  y ~ poisson_log(log_lambda[g] + u_r[riga] + u_c[colonna] + e);
}
generated quantities {
  vector[J] lambda_tipico = exp(log_lambda);                 // parcella tipica
  vector[J - 1] rapporto_vs_1 = exp(log_lambda[2:J] - log_lambda[1]);
}
