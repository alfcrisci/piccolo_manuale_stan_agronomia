// Capitolo 22 - Trend non lineare con spline penalizzate (P-spline bayesiana) (agridat::nass.wheat)
// mu = B * beta, con passeggiata aleatoria sui coefficienti: beta_k = beta_{k-1} + tau * z_k
data {
  int<lower=1> T;
  int<lower=3> K;                          // numero di funzioni base
  matrix[T, K] Bmat;                       // base B-spline calcolata in R (splines::bs, intercept = TRUE)
  vector[T] y;
}
parameters {
  real beta1;
  vector[K - 1] z;
  real<lower=0> tau;                       // quanto puo' piegarsi la curva
  real<lower=0> sigma;
}
transformed parameters {
  vector[K] beta;
  beta[1] = beta1;
  for (k in 2:K) beta[k] = beta[k - 1] + tau * z[k - 1];
}
model {
  beta1 ~ normal(5, 5);
  z ~ std_normal();
  tau ~ normal(0, 0.5);
  sigma ~ exponential(1);
  y ~ normal(Bmat * beta, sigma);
}
generated quantities {
  vector[T] mu = Bmat * beta;              // curva stimata
  vector[T - 1] incremento = mu[2:T] - mu[1:(T - 1)];   // variazione annua
}
