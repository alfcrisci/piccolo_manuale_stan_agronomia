// Capitolo 24 - Trend locale lineare (modello a stati), parametrizzazione NON CENTRATA (agridat::nass.soybean)
// livello_t = livello_{t-1} + pendenza_{t-1} + sigma_l * z_l ;  pendenza_t = pendenza_{t-1} + sigma_s * z_s ;  y_t ~ N(livello_t, sigma)
data {
  int<lower=3> T;
  vector[T] y;
  int<lower=0> H;                          // anni da prevedere
}
parameters {
  real l1;                                 // livello iniziale
  real s1;                                 // pendenza iniziale
  vector[T - 1] z_l;
  vector[T - 1] z_s;
  real<lower=0> sigma_l;                   // variabilita' del livello
  real<lower=0> sigma_s;                   // variabilita' della pendenza
  real<lower=0> sigma;                     // errore di osservazione
}
transformed parameters {
  vector[T] livello;
  vector[T] pendenza;
  livello[1] = l1;
  pendenza[1] = s1;
  for (t in 2:T) {
    livello[t] = livello[t - 1] + pendenza[t - 1] + sigma_l * z_l[t - 1];
    pendenza[t] = pendenza[t - 1] + sigma_s * z_s[t - 1];
  }
}
model {
  l1 ~ normal(y[1], 1);
  s1 ~ normal(0, 0.2);
  z_l ~ std_normal();
  z_s ~ std_normal();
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
