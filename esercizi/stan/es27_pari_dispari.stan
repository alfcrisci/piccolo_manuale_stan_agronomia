// Esercizio 27 - Modello spaziale con un effetto per le colonne pari (semina a serpentina)
// z = rep + genotipo (casuale) + [tendenza lungo le righe + tendenza lungo le colonne] + errore
// La risposta e' standardizzata dentro Stan; i risultati tornano nella scala originale.
data {
  int<lower=1> N;
  int<lower=2> G;                          // genotipi
  int<lower=2> R;                          // repliche
  int<lower=2> NR;                         // righe del campo
  int<lower=2> NC;                         // colonne del campo
  array[N] int<lower=1, upper=G> gen;
  array[N] int<lower=1, upper=R> rep;
  array[N] int<lower=1, upper=NR> riga;
  array[N] int<lower=1, upper=NC> colonna;
  vector[N] y;
  int<lower=0, upper=1> spaziale;
  vector[N] pari;                          // 1 se la colonna e' pari
}
transformed data {
  real m = mean(y);
  real s = sd(y);
  vector[N] z = (y - m) / s;
}
parameters {
  sum_to_zero_vector[R] beta_rep;
  vector[G] z_g;
  real<lower=0> s_g;                       // sd genetica
  vector[NR - 1] z_r;
  vector[NC - 1] z_c;
  real<lower=0> s_r;                       // quanto cambia la fertilita' da una riga alla successiva
  real<lower=0> s_c;
  real<lower=0> s_e;                       // errore di parcella
  real beta_pari;                          // ESERCIZIO: effetto delle colonne pari
}
transformed parameters {
  vector[G] u_g = s_g * z_g;
  vector[NR] t_r = rep_vector(0, NR);      // passeggiata aleatoria lungo le righe
  vector[NC] t_c = rep_vector(0, NC);
  if (spaziale) {
    for (k in 2:NR) t_r[k] = t_r[k - 1] + s_r * z_r[k - 1];
    for (k in 2:NC) t_c[k] = t_c[k - 1] + s_c * z_c[k - 1];
    t_r = t_r - mean(t_r);
    t_c = t_c - mean(t_c);
  }
}
model {
  vector[N] mu = beta_rep[rep] + u_g[gen] + t_r[riga] + t_c[colonna] + beta_pari * pari;
  beta_pari ~ normal(0, 1);
  beta_rep ~ normal(0, 1);
  z_g ~ std_normal();
  s_g ~ normal(0, 1);
  z_r ~ std_normal();
  z_c ~ std_normal();
  s_r ~ normal(0, 0.5);
  s_c ~ normal(0, 0.5);
  s_e ~ normal(0, 1);
  z ~ normal(mu, s_e);
}
generated quantities {
  real effetto_pari = s * beta_pari;         // nella scala originale
  real H2 = square(s_g) / (square(s_g) + square(s_e) / R);  // ereditabilita' (media su R repliche)
  vector[G] valore_genetico = m + s * u_g;                  // BLUP bayesiano, scala originale
  vector[N] log_lik;
  {
    vector[N] mu = beta_rep[rep] + u_g[gen] + t_r[riga] + t_c[colonna] + beta_pari * pari;
    for (i in 1:N) log_lik[i] = normal_lpdf(z[i] | mu[i], s_e) - log(s);
  }
}
