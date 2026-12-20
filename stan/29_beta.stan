// Capitolo 29 - Percentuali di malattia: regressione beta
// y ~ Beta(media mu, precisione phi),  logit(mu) = alfa + genotipo + ambiente
data {
  int<lower=1> N;
  int<lower=2> G;
  int<lower=2> E;
  array[N] int<lower=1, upper=G> gen;
  array[N] int<lower=1, upper=E> amb;
  vector<lower=0, upper=1>[N] y;           // proporzione di foglia colpita, gia' senza 0 e 1
}
parameters {
  real alfa;
  vector[G] z_g;
  vector[E] z_e;
  real<lower=0> s_g;                       // variabilita' tra genotipi (logit)
  real<lower=0> s_e;                       // variabilita' tra ambienti (logit)
  real<lower=0> phi;                       // precisione: grande = poca dispersione
}
transformed parameters {
  vector[G] u_g = s_g * z_g;
  vector[E] u_e = s_e * z_e;
}
model {
  alfa ~ normal(-3, 2);
  z_g ~ std_normal();
  z_e ~ std_normal();
  s_g ~ normal(0, 1.5);
  s_e ~ normal(0, 1.5);
  phi ~ exponential(0.05);
  y ~ beta_proportion(inv_logit(alfa + u_g[gen] + u_e[amb]), phi);
}
generated quantities {
  vector[G] severita_gen = inv_logit(alfa + u_g);   // severita' attesa nell'ambiente "tipico"
  array[G] int rango;                               // 1 = il piu' resistente
  for (g in 1:G) rango[g] = rank(u_g, g) + 1;
}
