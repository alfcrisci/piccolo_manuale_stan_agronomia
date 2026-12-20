// Capitolo 1 - Stimare media e deviazione standard (datasets::PlantGrowth, piante testimone)
// y_i ~ Normale(mu, sigma)
data {
  int<lower=1> N;            // numero di piante
  vector[N] y;               // peso secco delle piante (g)
  real soglia;               // valore di riferimento
}
parameters {
  real mu;                   // peso medio
  real<lower=0> sigma;       // deviazione standard
}
model {
  // priors debolmente informative per un peso di qualche grammo
  mu ~ normal(5, 5);
  sigma ~ exponential(1);
  // verosimiglianza
  y ~ normal(mu, sigma);
}
generated quantities {
  real cv = sigma / mu;                   // coefficiente di variazione
  real p_sopra_soglia = mu > soglia;      // indicatore: la media supera la soglia?
  array[N] real y_rep = normal_rng(rep_vector(mu, N), sigma);  // dati replicati
}
