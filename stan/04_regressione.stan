// Capitolo 4 - Regressione lineare: resa del mais e dose di azoto (agridat::lasrosas.corn)
// y_i ~ Normale(a + b * x_i, sigma)
data {
  int<lower=1> N;
  vector[N] x;               // dose di azoto (kg/ha)
  vector[N] y;               // resa (q/ha)
}
transformed data {
  real x_med = mean(x);
  vector[N] xc = x - x_med;  // covariata centrata: campionamento piu' efficiente
}
parameters {
  real a_c;                  // resa alla dose media
  real b;                    // q/ha per kg/ha di azoto
  real<lower=0> sigma;
}
model {
  a_c ~ normal(70, 30);      // rese di mais tra 10 e 130 q/ha
  b ~ normal(0, 0.5);        // +/- 1 q/ha ogni kg di N e' gia' moltissimo
  sigma ~ exponential(0.1);
  y ~ normal(a_c + b * xc, sigma);
}
generated quantities {
  real a = a_c - b * x_med;                    // intercetta a dose zero
  real resa_100 = a + b * 100;                 // resa attesa con 100 kg/ha
  array[N] real y_rep = normal_rng(a_c + b * xc, sigma);
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | a_c + b * xc[i], sigma);
}
