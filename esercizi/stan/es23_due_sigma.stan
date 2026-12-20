// Esercizio 23 - Punto di cambiamento con variabilita' diversa prima e dopo cp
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
  real<lower=a_min + 2, upper=a_max - 2> cp;
  real a;
  real b1;
  real b2;
  real<lower=0> sigma1;                    // sd prima del cambiamento
  real<lower=0> sigma2;                    // sd dopo
}
model {
  vector[T] mu = a + b1 * fmin(anno - cp, 0) + b2 * fmax(anno - cp, 0);
  a ~ normal(5, 5);
  cp ~ normal((a_min + a_max) / 2, (a_max - a_min) / 4);
  b1 ~ normal(0, 0.2);
  b2 ~ normal(0, 0.2);
  sigma1 ~ exponential(1);
  sigma2 ~ exponential(1);
  // passaggio graduale (circa 2 anni) tra le due sd: un salto netto rende la
  // posteriori di cp a gradini e le catene restano bloccate in modi diversi
  vector[T] w = inv_logit(2 * (anno - cp));
  y ~ normal(mu, (1 - w) * sigma1 + w * sigma2);
}
generated quantities {
  real rapporto_sigma = sigma2 / sigma1;
}
