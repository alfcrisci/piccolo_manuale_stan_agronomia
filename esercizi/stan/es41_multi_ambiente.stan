// Esercizio 41 - Prova multi-ambiente: 3 trattamenti in 30 ambienti (5 siti x 6 anni), 4 blocchi
// per ambiente. Effetti casuali di ambiente, blocco entro ambiente e trattamento x ambiente.
data {
  int<lower=1> N;
  int<lower=2> K;                            // trattamenti (1 = FR, 2 = VR, 3 = ZR)
  int<lower=2> E;                            // ambienti
  int<lower=2> B;                            // blocchi per ambiente
  array[N] int<lower=1, upper=K> tratt;
  array[N] int<lower=1, upper=E> amb;
  array[N] int<lower=1, upper=B> blocco;
  vector[N] y;                               // resa, t/ha
  real delta_pareggio;                       // differenza di resa VR - FR che pareggia i costi (t/ha)
}
parameters {
  vector[K] mu;                              // medie dei trattamenti nell'ambiente medio
  real<lower=0> s_a;                         // ambienti
  real<lower=0> s_b;                         // blocchi entro ambiente
  real<lower=0> s_ta;                        // interazione trattamento x ambiente
  real<lower=0> sigma;
  vector[E] u_a;                             // ambienti: centrata (12 parcelle per ambiente)
  matrix[B, E] z_b;
  matrix[K, E] z_ta;
}
transformed parameters {
  matrix[B, E] u_b = s_b * z_b;
  matrix[K, E] u_ta = s_ta * z_ta;
}
model {
  mu ~ normal(5.5, 1.5);
  s_a ~ normal(0, 1);
  s_b ~ normal(0, 0.5);
  s_ta ~ normal(0, 0.5);
  sigma ~ normal(0, 0.5);
  u_a ~ normal(0, s_a);
  to_vector(z_b) ~ std_normal();
  to_vector(z_ta) ~ std_normal();
  {
    vector[N] m;
    for (n in 1:N)
      m[n] = mu[tratt[n]] + u_a[amb[n]] + u_b[blocco[n], amb[n]] + u_ta[tratt[n], amb[n]];
    y ~ normal(m, sigma);
  }
}
generated quantities {
  real delta_medio = mu[2] - mu[1];                       // VR - FR nell'ambiente medio
  vector[E] delta_amb = delta_medio + (u_ta[2] - u_ta[1])';  // VR - FR in ogni ambiente
  // un ambiente nuovo: nuova interazione per FR e VR
  real delta_nuovo = delta_medio + normal_rng(0, s_ta) - normal_rng(0, s_ta);
  int vr_conviene_nuovo = delta_nuovo > delta_pareggio;
}
