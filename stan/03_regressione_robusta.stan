// Capitolo 3 - Regressione robusta con errori Student t (agridat::nass.corn, Iowa)
// y_t = a + b * (anno_t - anno medio) + e_t ;  e_t ~ Student t(nu, 0, sigma)  oppure  Normale(0, sigma)
data {
  int<lower=3> N;
  vector[N] anno;
  vector[N] y;                             // resa (t/ha)
  int<lower=0> H;                          // anni da prevedere
  vector[H] anno_prev;
  int<lower=0, upper=1> robusta;           // 1 = errori Student t, 0 = errori normali
}
transformed data {
  real a_med = mean(anno);
  vector[N] tc = anno - a_med;
}
parameters {
  real a;                                  // resa all'anno medio
  real b;                                  // trend (t/ha per anno)
  real<lower=0> sigma;                     // scala degli errori
  real<lower=1> nu;                        // gradi di liberta': piccoli = code pesanti
}
model {
  vector[N] mu = a + b * tc;
  a ~ normal(5, 5);
  b ~ normal(0, 0.5);
  sigma ~ exponential(1);
  nu ~ gamma(2, 0.1);                      // Juarez e Steel (2010); con robusta = 0 resta la prior
  if (robusta == 1) y ~ student_t(nu, mu, sigma);
  else y ~ normal(mu, sigma);
}
generated quantities {
  vector[N] log_lik;
  vector[N] peso;                          // peso di ogni anno nella stima (1 = pieno)
  vector[H] y_prev;
  real p_trend_positivo = b > 0;
  for (i in 1:N) {
    real mu_i = a + b * tc[i];
    if (robusta == 1) {
      log_lik[i] = student_t_lpdf(y[i] | nu, mu_i, sigma);
      peso[i] = (nu + 1) / (nu + square((y[i] - mu_i) / sigma));
    } else {
      log_lik[i] = normal_lpdf(y[i] | mu_i, sigma);
      peso[i] = 1;
    }
  }
  for (h in 1:H) {
    real mu_h = a + b * (anno_prev[h] - a_med);
    y_prev[h] = robusta == 1 ? student_t_rng(nu, mu_h, sigma) : normal_rng(mu_h, sigma);
  }
}
