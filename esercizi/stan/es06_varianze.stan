// Esercizio 6 - ANOVA a una via con una varianza diversa per ogni trattamento
data {
  int<lower=1> N;
  int<lower=2> J;
  array[N] int<lower=1, upper=J> g;
  vector[N] y;
}
parameters {
  vector[J] mu;
  vector<lower=0>[J] sigma;                // una sd per trattamento
}
model {
  mu ~ normal(30, 20);
  sigma ~ exponential(0.2);
  y ~ normal(mu[g], sigma[g]);
}
generated quantities {
  vector[J - 1] diff_vs_testimone = mu[2:J] - mu[1];
}
