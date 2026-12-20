// Esercizio 16a - Trend con errori AR(1), con log_lik condizionata per il LOO (agridat::nass.wheat)
// y_t = a + b * (t - t_med) + eta_t,   eta_t = phi * eta_{t-1} + e_t
data {
  int<lower=3> T;
  vector[T] anno;
  vector[T] y;
  int<lower=0> H;                          // anni da prevedere
}
transformed data {
  real t_med = mean(anno);
  vector[T] tc = anno - t_med;
}
parameters {
  real a;                                  // livello all'anno medio
  real b;                                  // trend (t/ha per anno)
  real<lower=-1, upper=1> phi;             // autocorrelazione
  real<lower=0> sigma;                     // sd dell'innovazione
}
model {
  vector[T] m = a + b * tc;
  a ~ normal(5, 5);
  b ~ normal(0, 0.2);
  phi ~ normal(0, 0.5);
  sigma ~ exponential(1);
  // prima osservazione: varianza stazionaria
  y[1] ~ normal(m[1], sigma / sqrt(1 - square(phi)));
  // le altre: condizionate alla precedente
  y[2:T] ~ normal(m[2:T] + phi * (y[1:(T - 1)] - m[1:(T - 1)]), sigma);
}
generated quantities {
  real p_trend_positivo = b > 0;
  vector[H] y_prev;
  {
    real eta = y[T] - (a + b * tc[T]);
    for (h in 1:H) {
      eta = phi * eta + normal_rng(0, sigma);
      y_prev[h] = a + b * (tc[T] + h) + eta;
    }
  }
  vector[T] log_lik;
  {
    vector[T] m = a + b * tc;
    log_lik[1] = normal_lpdf(y[1] | m[1], sigma / sqrt(1 - square(phi)));
    for (t in 2:T) log_lik[t] = normal_lpdf(y[t] | m[t] + phi * (y[t - 1] - m[t - 1]), sigma);
  }
}
