// Capitolo 6 - ANOVA a una via, parametrizzazione delle medie (agricolae::sweetpotato)
// y_i ~ Normale(mu[g_i], sigma)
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
  mu ~ normal(30, 20);                     // t/ha di patata dolce
  sigma ~ exponential(0.2);
  y ~ normal(mu[g], sigma);
}
generated quantities {
  vector[J - 1] diff_vs_testimone = mu[2:J] - mu[1];   // contrasti con il trattamento 1
}
