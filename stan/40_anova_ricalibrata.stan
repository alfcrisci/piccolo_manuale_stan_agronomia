// Capitolo 40 - lo stesso modello del capitolo 6, con priors sulla scala delle rese simulate
// (medie intorno a 4 t/ha, deviazione standard di parcella intorno a 0,3 t/ha)
data {
  int<lower=1> N;
  int<lower=2> J;                          // numero di trattamenti
  array[N] int<lower=1, upper=J> g;        // trattamento di ogni osservazione
  vector[N] y;
}
parameters {
  vector[J] mu;                            // una media per trattamento
  real<lower=0> sigma;
}
model {
  mu ~ normal(4, 2);                       // t/ha: rese plausibili tra 0 e 8
  sigma ~ exponential(2);                  // media a priori 0,5 t/ha
  y ~ normal(mu[g], sigma);
}
generated quantities {
  vector[J - 1] diff_vs_testimone = mu[2:J] - mu[1];   // contrasti con il trattamento 1
}
