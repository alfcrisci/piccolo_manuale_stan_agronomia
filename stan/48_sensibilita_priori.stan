// Capitolo 48 - Sensibilita' alle priors: differenze appaiate VR - FR per blocco
// d_b ~ Normale(delta, sigma_d); la prior su delta e' una mistura di due normali:
// peso * N(m1, s1) + (1 - peso) * N(m2, s2). Con peso = 1 e' una normale semplice.
data {
  int<lower=2> N;                          // blocchi
  vector[N] d;                             // differenze VR - FR (t/ha)
  real m1;                                 // prior principale su delta
  real<lower=0> s1;
  real<lower=0, upper=1> peso;             // peso della componente principale
  real m2;                                 // componente vaga della mistura
  real<lower=0> s2;
  real<lower=0> scala_sigma;               // half-normal su sigma_d
  real prezzo;                             // EUR/t
  real costo_diff;                         // costi VR - FR (EUR/ha), azoto incluso
  real soglia;                             // soglia agronomica (t/ha)
}
parameters {
  real delta;                              // effetto medio VR - FR (t/ha)
  real<lower=0> sigma_d;                   // sd delle differenze tra blocchi
}
model {
  if (peso < 1)
    target += log_mix(peso, normal_lpdf(delta | m1, s1), normal_lpdf(delta | m2, s2));
  else
    delta ~ normal(m1, s1);
  sigma_d ~ normal(0, scala_sigma);
  d ~ normal(delta, sigma_d);
}
generated quantities {
  // probabilita' che delta venga dalla componente principale, dato delta
  real peso_post = 1;
  if (peso < 1) {
    real l1 = log(peso) + normal_lpdf(delta | m1, s1);
    real l2 = log1m(peso) + normal_lpdf(delta | m2, s2);
    peso_post = exp(l1 - log_sum_exp(l1, l2));
  }
  real d_nuovo = normal_rng(delta, sigma_d);                // un nuovo blocco
  real margine_medio = prezzo * delta - costo_diff;         // EUR/ha, effetto medio
  real margine_nuovo = prezzo * d_nuovo - costo_diff;       // EUR/ha, nuova parcella
  int vr_migliore = delta > 0;
  int rilevante = delta > soglia;
  vector[N] log_lik;
  for (n in 1:N) log_lik[n] = normal_lpdf(d[n] | delta, sigma_d);
}
