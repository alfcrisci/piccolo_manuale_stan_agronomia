// Capitolo 42 - Dalla posteriori alla decisione: margine parziale e rischio di FR, VR, ZR.
// Modello di resa a blocchi randomizzati; margini e rischio nelle generated quantities.
data {
  int<lower=1> N;
  int<lower=2> K;                            // strategie (1 = FR, 2 = VR, 3 = ZR)
  int<lower=2> B;                            // blocchi
  vector[N] y;                               // resa, t/ha
  array[N] int<lower=1, upper=K> tratt;
  array[N] int<lower=1, upper=B> blocco;
  // economia: M = prezzo * resa - costo_N * dose_N - costo_oper
  real<lower=0> prezzo;                      // EUR/t di granella (prezzo atteso)
  real<lower=0> sd_log_prezzo;               // incertezza di mercato sul prezzo (0 = prezzo noto)
  real<lower=0> costo_N;                     // EUR/kg di N
  vector<lower=0>[K] dose_N;                 // kg N/ha
  vector<lower=0>[K] costo_oper;             // EUR/ha
  real soglia_margine;                       // EUR/ha, es. 1000
}
transformed data {
  vector[K] costo = costo_N * dose_N + costo_oper;     // costi variabili, EUR/ha
}
parameters {
  vector[K] mu;                              // resa media delle strategie
  real<lower=0> sigma;                       // sd residua tra parcelle
  real<lower=0> tau;                         // sd tra blocchi
  vector[B] z;
}
model {
  mu ~ normal(6, 1.5);
  sigma ~ exponential(2);
  tau ~ normal(0, 0.5);
  z ~ std_normal();
  y ~ normal(mu[tratt] + tau * z[blocco], sigma);
}
generated quantities {
  // 1. margine medio: incertezza sulla sola media
  vector[K] margine_medio = prezzo * mu - costo;
  // 2. margine di una parcella nuova, in un blocco nuovo e con un prezzo nuovo,
  //    gli stessi per le tre strategie
  real prezzo_nuovo = prezzo * exp(normal_rng(-0.5 * square(sd_log_prezzo), sd_log_prezzo));
  real u_nuovo = normal_rng(0, tau);
  vector[K] resa_nuova;
  for (k in 1:K)
    resa_nuova[k] = normal_rng(mu[k] + u_nuovo, sigma);
  vector[K] margine_nuovo = prezzo_nuovo * resa_nuova - costo;
  // 3. rischio e rimpianto (regret), calcolati per ogni campione
  array[K] int sotto_soglia;
  vector[K] rimpianto = max(margine_nuovo) - margine_nuovo;
  int migliore = sort_indices_desc(margine_nuovo)[1];
  for (k in 1:K)
    sotto_soglia[k] = margine_nuovo[k] < soglia_margine;
  real delta_VR_FR = margine_nuovo[2] - margine_nuovo[1];
  vector[N] log_lik;
  for (n in 1:N)
    log_lik[n] = normal_lpdf(y[n] | mu[tratt[n]] + tau * z[blocco[n]], sigma);
}
