// Capitolo 18 - Regressione logistica mista con effetto casuale della capsula (agridat::crowder.seeds)
// y_i ~ Binomiale(n_i, inv_logit(alpha[trt_i] + u[capsula_i]))
data {
  int<lower=1> N;                          // capsule
  int<lower=2> K;                          // trattamenti (genotipo x estratto)
  array[N] int<lower=1, upper=K> trt;
  array[N] int<lower=0> n;
  array[N] int<lower=0> y;
}
parameters {
  vector[K] alpha;                         // logit della germinazione per trattamento
  vector[N] z;
  real<lower=0> sigma_u;                   // variabilita' tra capsule (scala logit)
}
transformed parameters {
  vector[N] u = sigma_u * z;
}
model {
  alpha ~ normal(0, 2.5);
  z ~ std_normal();
  sigma_u ~ normal(0, 1);
  y ~ binomial_logit(n, alpha[trt] + u);
}
generated quantities {
  vector[K] p_tipica = inv_logit(alpha);   // germinazione della capsula "tipica" (u = 0)
  vector[K] p_media;                       // germinazione media sulla popolazione di capsule
  for (k in 1:K) {
    real s = 0;
    for (j in 1:1000) s += inv_logit(alpha[k] + normal_rng(0, sigma_u));
    p_media[k] = s / 1000;
  }
}
