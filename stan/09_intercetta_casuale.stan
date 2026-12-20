// Capitolo 9b - Blocchi come effetto casuale, parametrizzazione NON CENTRATA (agridat::omer.sorghum)
// u_b = sigma_b * z_b,  z_b ~ Normale(0, 1)
data {
  int<lower=1> N;
  int<lower=2> J;
  int<lower=2> B;
  array[N] int<lower=1, upper=J> g;
  array[N] int<lower=1, upper=B> blk;
  vector[N] y;
}
parameters {
  vector[J] mu;                    // medie dei genotipi (effetto fisso)
  vector[B] z;                     // effetti di blocco standardizzati
  real<lower=0> sigma_b;           // sd tra blocchi
  real<lower=0> sigma;             // sd residua
}
transformed parameters {
  vector[B] u = sigma_b * z;
}
model {
  mu ~ normal(5, 5);
  z ~ std_normal();
  sigma_b ~ normal(0, 0.5);        // half-normal: sd tra blocchi quasi certamente < 1 t/ha
  sigma ~ exponential(1);
  y ~ normal(mu[g] + u[blk], sigma);
}
generated quantities {
  real icc = square(sigma_b) / (square(sigma_b) + square(sigma));  // quota di varianza dei blocchi
}
