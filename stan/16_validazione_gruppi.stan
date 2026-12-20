// Capitolo 16 - Validazione per gruppi: frumento duro in piu' siti e annate
// resa = alpha + trattamento + [suolo + acqua + trattamento x acqua] + sito + annata + errore
// Le righe di verifica (_t) non entrano nella verosimiglianza. Un sito o un'annata senza
// righe di stima resta nel modello: il suo effetto viene dalla sola distribuzione dei siti
// (o delle annate), cioe' e' la previsione per un sito (o un'annata) nuovo.
functions {
  vector media(array[] int tratt, array[] int sito, array[] int anno, vector suolo,
               vector acqua, int con_cov, real alpha, vector b_tratt, real b_suolo,
               real b_acqua, vector b_tratt_acqua, vector u_sito, vector u_anno) {
    vector[3] bt = append_row(0, b_tratt);              // FR = riferimento
    vector[3] bta = append_row(0, b_tratt_acqua);
    vector[size(tratt)] mu = alpha + bt[tratt] + u_sito[sito] + u_anno[anno];
    if (con_cov == 1)
      mu += b_suolo * suolo + b_acqua * acqua + bta[tratt] .* acqua;
    return mu;
  }
}
data {
  int<lower=1> N;
  int<lower=1> S;                          // siti (compresi quelli senza dati)
  int<lower=1> A;                          // annate (comprese quelle senza dati)
  array[N] int<lower=1, upper=3> tratt;    // 1 = FR, 2 = VR, 3 = ZR
  array[N] int<lower=1, upper=S> sito;
  array[N] int<lower=1, upper=A> anno;
  vector[N] suolo;                         // indice di suolo, centrato sulla stima
  vector[N] acqua;                         // indice idrico, centrato sulla stima
  vector[N] y;                             // resa (t/ha)
  int<lower=0, upper=1> con_cov;           // 0 = M0 (senza covariate), 1 = M1
  int<lower=0> N_t;                        // righe di verifica
  array[N_t] int<lower=1, upper=3> tratt_t;
  array[N_t] int<lower=1, upper=S> sito_t;
  array[N_t] int<lower=1, upper=A> anno_t;
  vector[N_t] suolo_t;
  vector[N_t] acqua_t;
  vector[N_t] y_t;
}
parameters {
  real alpha;
  vector[2] b_tratt;                       // VR - FR, ZR - FR
  real b_suolo;
  real b_acqua;
  vector[2] b_tratt_acqua;                 // risposta all'acqua diversa per VR e ZR
  vector[S] z_sito;
  vector[A] z_anno;
  real<lower=0> s_sito;
  real<lower=0> s_anno;
  real<lower=0> sigma;
}
transformed parameters {
  vector[S] u_sito = s_sito * z_sito;      // non centrata
  vector[A] u_anno = s_anno * z_anno;
}
model {
  alpha ~ normal(5.5, 1.5);                // t/ha di frumento duro
  b_tratt ~ normal(0, 0.6);
  b_suolo ~ normal(0, 0.7);
  b_acqua ~ normal(0, 0.7);
  b_tratt_acqua ~ normal(0, 0.35);
  z_sito ~ std_normal();
  z_anno ~ std_normal();
  s_sito ~ normal(0, 0.5);
  s_anno ~ normal(0, 0.5);
  sigma ~ normal(0, 0.7);
  y ~ normal(media(tratt, sito, anno, suolo, acqua, con_cov, alpha, b_tratt, b_suolo,
                   b_acqua, b_tratt_acqua, u_sito, u_anno), sigma);
}
generated quantities {
  vector[N] log_lik;                       // per PSIS-LOO sulle righe di stima
  vector[N_t] log_lik_t;                   // per la validazione sulle righe escluse
  vector[N_t] y_rep_t;
  {
    vector[N] mu = media(tratt, sito, anno, suolo, acqua, con_cov, alpha, b_tratt, b_suolo,
                         b_acqua, b_tratt_acqua, u_sito, u_anno);
    vector[N_t] mu_t = media(tratt_t, sito_t, anno_t, suolo_t, acqua_t, con_cov, alpha,
                             b_tratt, b_suolo, b_acqua, b_tratt_acqua, u_sito, u_anno);
    for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
    for (n in 1:N_t) {
      log_lik_t[n] = normal_lpdf(y_t[n] | mu_t[n], sigma);
      y_rep_t[n] = normal_rng(mu_t[n], sigma);
    }
  }
}
