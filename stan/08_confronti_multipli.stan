// Capitolo 8 - Confronti multipli con medie gerarchiche (shrinkage) (statforbiology WinterWheat2002)
// y_i = mu[g_i] + blocco[b_i] + e_i ;  mu_j ~ Normale(mu0, tau)
data {
  int<lower=1> N;
  int<lower=2> J;                          // genotipi
  int<lower=2> B;                          // blocchi
  array[N] int<lower=1, upper=J> g;
  array[N] int<lower=1, upper=B> blk;
  vector[N] y;
}
parameters {
  real mu0;                                // media generale
  real<lower=0> tau;                       // dispersione tra genotipi
  vector[J] z;                             // non centrata
  sum_to_zero_vector[B] blocco;            // effetti di blocco a somma zero (Stan >= 2.36)
  real<lower=0> sigma;
}
transformed parameters {
  vector[J] mu = mu0 + tau * z;            // medie dei genotipi
}
model {
  mu0 ~ normal(5, 5);
  tau ~ normal(0, 2);                      // half-normal
  z ~ std_normal();
  blocco ~ normal(0, 2);
  sigma ~ exponential(1);
  y ~ normal(mu[g] + blocco[blk], sigma);
}
generated quantities {
  array[J] int rango;                      // 1 = genotipo migliore
  array[J] int migliore;                   // 1 se e' il migliore in questa iterazione
  for (j in 1:J) {
    rango[j] = J - rank(mu, j);
    migliore[j] = rango[j] == 1;
  }
}
