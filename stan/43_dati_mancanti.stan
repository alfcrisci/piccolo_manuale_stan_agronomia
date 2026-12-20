// Capitolo 43 - Dati mancanti non casuali: modello di selezione.
// La resa di ogni parcella (raccolta o persa) segue il modello dell'esito;
// la probabilita' che la parcella venga raccolta dipende dalla resa stessa.
// gamma1 e' FISSATO dall'utente: i dati osservati non lo identificano.
data {
  int<lower=1> N;                              // parcelle pianificate
  int<lower=1> B;                              // blocchi
  int<lower=1> K;                              // trattamenti (1 = FR, 2 = VR, 3 = ZR)
  array[N] int<lower=1, upper=K> tratt;
  array[N] int<lower=1, upper=B> blocco;
  array[N] int<lower=0, upper=1> oss;          // 1 = resa osservata, 0 = parcella persa
  vector[N] resa;                              // valore qualsiasi (es. 0) dove oss = 0
  real gamma1;                                 // scenario: log-odds di raccolta per 1 t/ha
}
transformed data {
  int N_mis = N - sum(oss);
  array[N - N_mis] int i_oss;                  // posizioni delle parcelle raccolte
  array[N_mis] int i_mis;                      // posizioni delle parcelle perse
  {
    int a = 1;
    int b = 1;
    for (n in 1:N) {
      if (oss[n] == 1) { i_oss[a] = n; a += 1; }
      else             { i_mis[b] = n; b += 1; }
    }
  }
}
parameters {
  vector[K] mu;                                // medie dei trattamenti, t/ha
  real<lower=0> sigma;
  real<lower=0> s_blocco;
  vector[B] z_blocco;
  real gamma0;                                 // log-odds di raccolta a 6 t/ha
  vector[N_mis] resa_mis;                      // rese delle parcelle perse (incognite)
}
transformed parameters {
  vector[B] u_blocco = s_blocco * z_blocco;
}
model {
  vector[N] m = mu[tratt] + u_blocco[blocco];
  vector[N] resa_tutte = resa;                 // rese complete: osservate + incognite
  resa_tutte[i_mis] = resa_mis;
  mu ~ normal(6, 1.5);
  sigma ~ exponential(2);
  s_blocco ~ normal(0, 0.5);
  z_blocco ~ std_normal();
  gamma0 ~ normal(0, 2);
  // modello dell'esito: stessa distribuzione per parcelle raccolte e perse
  resa[i_oss] ~ normal(m[i_oss], sigma);
  resa_mis ~ normal(m[i_mis], sigma);         // e' la loro priori (stanc --warn-pedantic
                                               // segnala a torto "no priors")
  // modello di selezione: la parcella e' raccolta (oss = 1) o persa (oss = 0)
  oss ~ bernoulli_logit(gamma0 + gamma1 * (resa_tutte - 6));
}
generated quantities {
  real VR_FR = mu[2] - mu[1];
  real ZR_FR = mu[3] - mu[1];
  real media_perse = N_mis > 0 ? mean(resa_mis) : 0;  // resa media delle parcelle perse
}
