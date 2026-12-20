// Esercizio 17 - Curva logistica di crescita per trattamento, con correlazione CAR(1) tra rilievi
// mu[k, t] = L + (A_k - L) / (1 + exp(-(giorno_t - m_k) / s_k))
data {
  int<lower=1> P;
  int<lower=2> T;
  int<lower=2> K;
  array[P] int<lower=1, upper=K> trt;
  vector[T] giorno;
  matrix[P, T] Y;
}
transformed data {
  vector[T - 1] d = giorno[2:T] - giorno[1:(T - 1)];
}
parameters {
  real<lower=0> L;                         // peso iniziale comune
  vector<lower=0>[K] A;                    // peso finale (asintoto) per trattamento
  vector[K] m;                             // giorno di crescita piu' rapida
  vector<lower=0>[K] s;                    // scala (giorni)
  real<lower=0, upper=1> phi;
  real<lower=0> sigma;
}
model {
  L ~ normal(50, 10);
  A ~ normal(100, 30);
  m ~ normal(30, 10);
  s ~ normal(8, 5);
  phi ~ beta(2, 2);
  sigma ~ exponential(0.1);
  {
    vector[T - 1] rho = pow(phi, d);
    for (p in 1:P) {
      int k = trt[p];
      row_vector[T] mu = to_row_vector(L + (A[k] - L) ./ (1 + exp(-(giorno - m[k]) / s[k])));
      Y[p, 1] ~ normal(mu[1], sigma);
      for (t in 2:T)
        Y[p, t] ~ normal(mu[t] + rho[t - 1] * (Y[p, t - 1] - mu[t - 1]), sigma * sqrt(1 - square(rho[t - 1])));
    }
  }
}
generated quantities {
  vector[K - 1] diff_A = A[2:K] - A[1];    // differenza di peso finale rispetto a T1
}
