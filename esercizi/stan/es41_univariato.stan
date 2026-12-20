// Esercizio 41 - Una sola risposta (resa o proteina), stessi trattamenti e blocchi del cap. 41
data {
  int<lower=1> N;
  int<lower=2> K;                            // trattamenti (1 = FR, 2 = VR, 3 = ZR)
  int<lower=2> B;                            // blocchi
  vector[N] y;
  array[N] int<lower=1, upper=K> tratt;
  array[N] int<lower=1, upper=B> blocco;
  real centro;                               // centro della priori sulle medie
  real<lower=0> scala;                       // sd della priori sulle medie
}
parameters {
  vector[K] mu;
  real<lower=0> sigma;
  real<lower=0> tau;
  vector[B] z;
}
transformed parameters {
  vector[B] u = tau * z;                     // effetti di blocco, non centrata
}
model {
  mu ~ normal(centro, scala);
  sigma ~ exponential(1.5);
  tau ~ normal(0, 0.5);
  z ~ std_normal();
  y ~ normal(mu[tratt] + u[blocco], sigma);
}
generated quantities {
  real delta = mu[2] - mu[1];                // VR - FR
}
