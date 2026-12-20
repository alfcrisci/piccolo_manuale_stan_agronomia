// Capitolo 44 - Effetto di VR rispetto a FR: confronto naive e aggiustato.
// Le covariate da aggiustare sono passate come matrice X (anche con zero colonne):
// nessuna (naive), solo pre-trattamento (suolo, pendenza), oppure anche NDVI post-trattamento.
data {
  int<lower=1> N;                              // parcelle
  int<lower=1> B;                              // blocchi
  array[N] int<lower=1, upper=B> blocco;
  vector<lower=0, upper=1>[N] vr;              // 1 = VR, 0 = FR
  int<lower=0> P;                              // numero di covariate
  matrix[N, P] X;                              // covariate centrate
  vector[N] resa;                              // t/ha
}
parameters {
  real alpha;                                  // resa media FR, t/ha
  real effetto_vr;                             // coefficiente di VR: il suo significato
                                               // dipende da cosa c'e' in X
  vector[P] beta;
  real<lower=0> sigma;
  real<lower=0> s_blocco;
  vector[B] z_blocco;
}
transformed parameters {
  vector[B] u_blocco = s_blocco * z_blocco;
}
model {
  vector[N] m = alpha + effetto_vr * vr + X * beta + u_blocco[blocco];
  alpha ~ normal(5.5, 1.5);
  effetto_vr ~ normal(0, 0.7);
  beta ~ normal(0, 1);
  sigma ~ normal(0, 0.7);
  s_blocco ~ normal(0, 0.5);
  z_blocco ~ std_normal();
  resa ~ normal(m, sigma);
}
generated quantities {
  vector[N] log_lik;
  {
    vector[N] m = alpha + effetto_vr * vr + X * beta + u_blocco[blocco];
    for (n in 1:N) log_lik[n] = normal_lpdf(resa[n] | m[n], sigma);
  }
}
