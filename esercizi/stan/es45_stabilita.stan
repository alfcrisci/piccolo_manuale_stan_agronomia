// Esercizio 45 (aggiuntivo) - Stabilita' pluriennale della resa per cella:
// resa = mu + cella + anno + errore. Celle: effetto casuale a somma zero, non centrato.
// Anni: solo 6, effetti fissi a somma zero (con una scala gerarchica su 6 anni il campionatore
// incontra un imbuto e produce transizioni divergenti).
data {
  int<lower=1> N;
  int<lower=2> C;                                  // celle
  int<lower=2> A;                                  // anni
  array[N] int<lower=1, upper=C> cella;
  array[N] int<lower=1, upper=A> anno;
  vector[N] y;                                     // resa, t/ha
}
parameters {
  real mu;
  real<lower=0> tau_cella;
  real<lower=0> sigma;
  sum_to_zero_vector[C] z_cella;
  sum_to_zero_vector[A] u_anno;                    // scostamento dell'anno, t/ha
}
transformed parameters {
  vector[C] u_cella = tau_cella * z_cella;         // scostamento permanente della cella, t/ha
}
model {
  mu ~ normal(5.5, 1.5);
  tau_cella ~ normal(0, 0.7);
  sigma ~ normal(0, 0.5);
  z_cella ~ std_normal();
  u_anno ~ normal(0, 1);
  y ~ normal(mu + u_cella[cella] + u_anno[anno], sigma);
}
generated quantities {
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | mu + u_cella[cella[i]] + u_anno[anno[i]], sigma);
}
