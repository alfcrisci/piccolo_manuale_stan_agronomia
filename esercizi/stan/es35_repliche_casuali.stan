// Esercizio 35 - Alfa-lattice con repliche casuali. Capitolo 35 - Disegno alfa-lattice: blocchi incompleti entro replica (agridat::john.alpha)
// y = mu_g + rep + blocco(rep) + e ;  con blocchi = 0 si torna al blocco randomizzato completo
data {
  int<lower=1> N;
  int<lower=2> G;
  int<lower=2> R;                          // repliche
  int<lower=2> B;                          // blocchi incompleti (in totale)
  array[N] int<lower=1, upper=G> gen;
  array[N] int<lower=1, upper=R> rep;
  array[N] int<lower=1, upper=B> blk;
  vector[N] y;
  int<lower=0, upper=1> blocchi;           // 1 = usa i blocchi incompleti
}
parameters {
  vector[G] mu;
  vector[R] z_r;
  real<lower=0> s_r;                       // ESERCIZIO: repliche casuali
  vector[B] z_b;
  real<lower=0> s_b;
  real<lower=0> sigma;
}
transformed parameters {
  vector[B] u_b = blocchi ? s_b * z_b : rep_vector(0, B);
  vector[R] beta_rep = s_r * z_r;
}
model {
  mu ~ normal(5, 5);
  z_r ~ std_normal();
  s_r ~ normal(0, 0.5);
  z_b ~ std_normal();
  s_b ~ normal(0, 0.5);
  sigma ~ exponential(1);
  y ~ normal(mu[gen] + beta_rep[rep] + u_b[blk], sigma);
}
generated quantities {
  real se_diff = sigma * sqrt(2.0 / R);   // errore standard approssimato di una differenza tra due genotipi
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | mu[gen[i]] + beta_rep[rep[i]] + u_b[blk[i]], sigma);
}
