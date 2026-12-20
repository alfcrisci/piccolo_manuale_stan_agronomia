// Capitolo 10 - Split-plot: irrigazione (parcella principale) x varieta' (sub-parcella) (nlme::Oats)
// y = mu[a, v] + blocco[r] + w[parcella principale] + e
data {
  int<lower=1> N;
  int<lower=2> A;                          // livelli del fattore principale
  int<lower=2> V;                          // livelli del fattore secondario
  int<lower=2> R;                          // blocchi
  int<lower=1> W;                          // parcelle principali (R * A)
  array[N] int<lower=1, upper=A> a;
  array[N] int<lower=1, upper=V> v;
  array[N] int<lower=1, upper=R> blk;
  array[N] int<lower=1, upper=W> pp;       // parcella principale di ogni sub-parcella
  vector[N] y;
}
parameters {
  matrix[A, V] mu;                         // medie di cella
  vector[R] z_b;
  vector[W] z_w;
  real<lower=0> sigma_b;                   // blocchi
  real<lower=0> sigma_w;                   // errore delle parcelle principali
  real<lower=0> sigma;                     // errore delle sub-parcelle
}
transformed parameters {
  vector[R] u_b = sigma_b * z_b;
  vector[W] u_w = sigma_w * z_w;
}
model {
  to_vector(mu) ~ normal(5, 5);
  z_b ~ std_normal();
  z_w ~ std_normal();
  sigma_b ~ normal(0, 0.5);                // half-normal: 95% sotto 1 t/ha
  sigma_w ~ normal(0, 0.5);
  sigma ~ exponential(1);
  for (i in 1:N)
    y[i] ~ normal(mu[a[i], v[i]] + u_b[blk[i]] + u_w[pp[i]], sigma);
}
generated quantities {
  vector[A] media_A;                       // medie marginali del fattore principale
  vector[V] media_V;                       // medie marginali del fattore secondario
  for (i in 1:A) media_A[i] = mean(mu[i, ]);
  for (j in 1:V) media_V[j] = mean(mu[, j]);
}
