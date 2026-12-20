// Esercizio 30 - Punteggi ordinali nel tempo: livello e velocita' di peggioramento per genotipo
// eta = u_g + v_g * t + data_d   (t = data centrata e scalata)
data {
  int<lower=1> N;
  int<lower=2> K;
  int<lower=2> G;
  int<lower=2> D;                          // date di rilievo
  array[N] int<lower=1, upper=K> y;
  array[N] int<lower=1, upper=G> gen;
  array[N] int<lower=1, upper=D> data_ril;
  vector[N] t;
}
parameters {
  ordered[K - 1] cut;
  sum_to_zero_vector[D] beta_data;         // andamento medio della malattia nel tempo
  vector[G] z_u;
  vector[G] z_v;
  real<lower=0> s_u;
  real<lower=0> s_v;
}
transformed parameters {
  vector[G] u = s_u * z_u;                 // resistenza media del genotipo
  vector[G] v = s_v * z_v;                 // tenuta nel tempo: > 0 peggiora piu' lentamente
}
model {
  cut ~ normal(0, 5);
  beta_data ~ normal(0, 5);
  z_u ~ std_normal();
  z_v ~ std_normal();
  s_u ~ normal(0, 2);
  s_v ~ normal(0, 2);
  y ~ ordered_logistic(u[gen] + v[gen] .* t + beta_data[data_ril], cut);
}
