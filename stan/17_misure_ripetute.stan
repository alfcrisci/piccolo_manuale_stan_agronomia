// Capitolo 17 - Misure ripetute nel tempo sulla stessa pianta (agridat::pederson.lettuce.repeated)
// y[p, t] = mu[trattamento[p], t] + eta[p, t]
// correlazione tra due misure distanti d giorni: phi^d  (modello CAR(1), date non equidistanti)
data {
  int<lower=1> P;                          // piante
  int<lower=2> T;                          // date di rilievo
  int<lower=2> K;                          // trattamenti
  array[P] int<lower=1, upper=K> trt;
  vector[T] giorno;                        // giorno di ogni rilievo
  matrix[P, T] Y;                          // una riga per pianta
}
transformed data {
  vector[T - 1] d = giorno[2:T] - giorno[1:(T - 1)];   // giorni tra rilievi successivi
}
parameters {
  matrix[K, T] mu;                         // media di ogni trattamento a ogni data
  real<lower=0, upper=1> phi;              // correlazione a un giorno di distanza
  real<lower=0> sigma;                     // sd attorno alla media (uguale a ogni data)
}
model {
  vector[T - 1] rho = pow(phi, d);
  to_vector(mu) ~ normal(70, 50);
  phi ~ beta(2, 2);
  sigma ~ exponential(0.1);
  for (p in 1:P) {
    row_vector[T] m = mu[trt[p]];
    Y[p, 1] ~ normal(m[1], sigma);
    for (t in 2:T)
      Y[p, t] ~ normal(m[t] + rho[t - 1] * (Y[p, t - 1] - m[t - 1]),
                       sigma * sqrt(1 - square(rho[t - 1])));
  }
}
generated quantities {
  matrix[K - 1, T] diff_vs_1;              // differenza dal trattamento 1 a ogni data
  for (k in 2:K) diff_vs_1[k - 1] = mu[k] - mu[1];
  real rho_settimana = pow(phi, 7);        // correlazione a una settimana di distanza
}
