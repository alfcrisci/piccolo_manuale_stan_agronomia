// Esercizio 45 (aggiuntivo) - Suolo x clima in tre annate.
// L'indice di siccita' e' costante entro l'anno: il suo effetto principale coincide con
// l'effetto d'anno e non e' stimabile insieme a esso. Gli effetti d'anno (a somma zero) assorbono
// tutto cio' che e' comune all'anno; restano stimabili le interazioni siccita' x TWI e siccita' x argilla.
data {
  int<lower=1> N;
  int<lower=2> C;
  int<lower=2> A;
  array[N] int<lower=1, upper=C> cella;
  array[N] int<lower=1, upper=A> anno;
  vector[N] siccita;                               // indice di siccita' dell'anno
  vector[N] twi_c;                                 // TWI centrato
  vector[N] argilla_c;                             // argilla centrata, unita' di 5 punti %
  vector[N] y;                                     // resa, t/ha
}
parameters {
  real mu;
  real b_twi;
  real b_argilla;
  real b_sicc_twi;
  real b_sicc_argilla;
  sum_to_zero_vector[A] u_anno;                    // effetti d'anno fissi
  real<lower=0> tau_cella;
  sum_to_zero_vector[C] z_cella;
  real<lower=0> sigma;
}
transformed parameters {
  vector[C] u_cella = tau_cella * z_cella;
}
model {
  mu ~ normal(5.5, 1.5);
  b_twi ~ normal(0, 0.4);
  b_argilla ~ normal(0, 0.4);
  b_sicc_twi ~ normal(0, 0.3);
  b_sicc_argilla ~ normal(0, 0.3);
  u_anno ~ normal(0, 1);
  tau_cella ~ normal(0, 0.5);
  z_cella ~ std_normal();
  sigma ~ normal(0, 0.5);
  y ~ normal(mu + b_twi * twi_c + b_argilla * argilla_c
             + b_sicc_twi * (siccita .* twi_c) + b_sicc_argilla * (siccita .* argilla_c)
             + u_anno[anno] + u_cella[cella], sigma);
}
