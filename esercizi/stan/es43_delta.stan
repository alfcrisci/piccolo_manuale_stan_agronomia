// Esercizio 43 - Analisi delta (pattern-mixture).
// Modello MAR sulle parcelle raccolte; le parcelle perse sono imputate dalla
// predittiva MAR e poi spostate di delta (t/ha). Per ogni delta della griglia si
// calcola VR - FR sulle 90 parcelle pianificate (raccolte + imputate).
data {
  int<lower=1> N;                              // parcelle raccolte
  int<lower=1> B;
  int<lower=1> K;
  array[N] int<lower=1, upper=K> tratt;
  array[N] int<lower=1, upper=B> blocco;
  vector[N] resa;
  int<lower=0> M;                              // parcelle perse
  array[M] int<lower=1, upper=K> tratt_mis;
  array[M] int<lower=1, upper=B> blocco_mis;
  int<lower=1> D;                              // numero di valori di delta
  vector[D] delta;                             // spostamenti ipotizzati, t/ha
}
transformed data {
  vector[K] n_k = rep_vector(0, K);            // parcelle pianificate per trattamento
  vector[K] somma_oss = rep_vector(0, K);
  for (n in 1:N) { n_k[tratt[n]] += 1; somma_oss[tratt[n]] += resa[n]; }
  for (m in 1:M) n_k[tratt_mis[m]] += 1;
}
parameters {
  vector[K] mu;
  real<lower=0> sigma;
  real<lower=0> s_blocco;
  vector[B] z_blocco;
}
transformed parameters {
  vector[B] u_blocco = s_blocco * z_blocco;
}
model {
  mu ~ normal(6, 1.5);
  sigma ~ exponential(2);
  s_blocco ~ normal(0, 0.5);
  z_blocco ~ std_normal();
  resa ~ normal(mu[tratt] + u_blocco[blocco], sigma);
}
generated quantities {
  vector[D] VR_FR_delta;
  {
    vector[K] somma_mis = rep_vector(0, K);    // rese imputate sotto MAR (delta = 0)
    vector[K] n_mis = rep_vector(0, K);
    for (m in 1:M) {
      somma_mis[tratt_mis[m]] += normal_rng(mu[tratt_mis[m]] + u_blocco[blocco_mis[m]], sigma);
      n_mis[tratt_mis[m]] += 1;
    }
    for (d in 1:D) {
      vector[K] media = (somma_oss + somma_mis + delta[d] * n_mis) ./ n_k;
      VR_FR_delta[d] = media[2] - media[1];
    }
  }
}
