// Capitolo 30 - Punteggi ordinali (scala 1-9): regressione logistica cumulativa
// P(y <= k) = inv_logit(c_k - eta),  eta = genotipo + replica
data {
  int<lower=1> N;
  int<lower=2> K;                          // numero di categorie
  int<lower=2> G;
  int<lower=2> R;
  array[N] int<lower=1, upper=K> y;
  array[N] int<lower=1, upper=G> gen;
  array[N] int<lower=1, upper=R> rep;
}
parameters {
  ordered[K - 1] cut;                      // soglie tra categorie
  vector[G] z_g;
  real<lower=0> s_g;
  sum_to_zero_vector[R] beta_rep;
}
transformed parameters {
  vector[G] u_g = s_g * z_g;               // > 0: punteggi piu' alti = piu' resistente
}
model {
  cut ~ normal(0, 5);
  z_g ~ std_normal();
  s_g ~ normal(0, 2);
  beta_rep ~ normal(0, 1);
  y ~ ordered_logistic(u_g[gen] + beta_rep[rep], cut);
}
generated quantities {
  matrix[G, K] prob;                       // probabilita' di ogni punteggio per genotipo
  vector[G] punteggio_atteso;
  for (g in 1:G) {
    prob[g, 1] = 1 - inv_logit(u_g[g] - cut[1]);
    for (k in 2:(K - 1)) prob[g, k] = inv_logit(u_g[g] - cut[k - 1]) - inv_logit(u_g[g] - cut[k]);
    prob[g, K] = inv_logit(u_g[g] - cut[K - 1]);
    punteggio_atteso[g] = dot_product(prob[g], linspaced_vector(K, 1, K));
  }
}
