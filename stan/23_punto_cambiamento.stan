// Capitolo 23 - Punto di cambiamento: due rette che si incontrano nell'anno cp (agridat::nass.corn)
// mu_t = a + b1 * min(t - cp, 0) + b2 * max(t - cp, 0)
data {
  int<lower=3> T;
  vector[T] anno;
  vector[T] y;
}
transformed data {
  real a_min = min(anno);
  real a_max = max(anno);
}
parameters {
  real<lower=a_min + 2, upper=a_max - 2> cp;  // anno del cambiamento
  real a;                                  // resa nell'anno del cambiamento
  real b1;                                 // pendenza prima
  real b2;                                 // pendenza dopo
  real<lower=0> sigma;
}
model {
  vector[T] mu = a + b1 * fmin(anno - cp, 0) + b2 * fmax(anno - cp, 0);
  a ~ normal(5, 5);
  b1 ~ normal(0, 0.2);
  b2 ~ normal(0, 0.2);
  sigma ~ exponential(1);
  y ~ normal(mu, sigma);
}
generated quantities {
  real cambio_pendenza = b2 - b1;
  real p_rallentamento = b2 < b1;
}
