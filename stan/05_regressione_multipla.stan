// Capitolo 5 - Regressione multipla in forma matriciale (agridat::lasrosas.corn)
// y = alpha + X * beta + e
data {
  int<lower=1> N;
  int<lower=1> K;            // numero di covariate (senza intercetta)
  matrix[N, K] X;            // covariate (meglio se standardizzate in R)
  vector[N] y;
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(70, 30);    // q/ha
  beta ~ normal(0, 10);      // effetto di 1 sd di covariata o di una variabile 0/1
  sigma ~ exponential(0.1);
  y ~ normal_id_glm(X, alpha, beta, sigma);   // equivale a normal(alpha + X * beta, sigma), piu' veloce
}
generated quantities {
  real R2;                                    // R^2 bayesiano
  {
    vector[N] mu = alpha + X * beta;
    R2 = variance(mu) / (variance(mu) + square(sigma));
  }
}
