// Capitolo 24 - Trend locale lineare (modello a stati), parametrizzazione CENTRATA (agridat::nass.soybean)
// livello_t ~ N(livello_{t-1} + pendenza_{t-1}, sigma_l) ;  pendenza_t ~ N(pendenza_{t-1}, sigma_s) ;  y_t ~ N(livello_t, sigma)
data {
  int<lower=3> T;
  vector[T] y;
  int<lower=0> H;                          // anni da prevedere
}
parameters {
  vector[T] livello;
  vector[T] pendenza;
  real<lower=0> sigma_l;                   // variabilita' del livello
  real<lower=0> sigma_s;                   // variabilita' della pendenza
  real<lower=0> sigma;                     // errore di osservazione
}
model {
  livello[1] ~ normal(y[1], 1);
  pendenza[1] ~ normal(0, 0.2);
  livello[2:T] ~ normal(livello[1:(T - 1)] + pendenza[1:(T - 1)], sigma_l);
  pendenza[2:T] ~ normal(pendenza[1:(T - 1)], sigma_s);
  sigma_l ~ normal(0, 0.2);
  sigma_s ~ normal(0, 0.02);
  sigma ~ exponential(2);
  y ~ normal(livello, sigma);
}
generated quantities {
  vector[H] y_prev;
  {
    real l = livello[T];
    real s = pendenza[T];
    for (h in 1:H) {
      l = l + s + normal_rng(0, sigma_l);
      s = s + normal_rng(0, sigma_s);
      y_prev[h] = normal_rng(l, sigma);
    }
  }
}
