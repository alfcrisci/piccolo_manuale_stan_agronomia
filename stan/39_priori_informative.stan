// Capitolo 39 - Priors da un esperimento precedente (agridat::lasrosas.corn: 1999 -> 2001)
// Come il capitolo 4, ma le priors di intercetta e pendenza arrivano come dati
data {
  int<lower=1> N;
  vector[N] x;                             // azoto (kg/ha)
  vector[N] y;                             // resa (q/ha)
  real a_media;  real<lower=0> a_sd;       // prior della resa alla dose di 65 kg/ha
  real b_media;  real<lower=0> b_sd;       // prior della pendenza
}
transformed data {
  vector[N] xc = x - 65;                   // centratura fissa, uguale nei due anni
}
parameters {
  real a_c;
  real b;
  real<lower=0> sigma;
}
model {
  a_c ~ normal(a_media, a_sd);
  b ~ normal(b_media, b_sd);
  sigma ~ exponential(0.1);
  y ~ normal(a_c + b * xc, sigma);
}
generated quantities {
  real guadagno_100 = 100 * b;             // q/ha in piu' con 100 kg di N
  real p_conviene = 100 * b > 5;           // P(guadagno > 5 q/ha)
}
