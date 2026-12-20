// Capitolo 32 - Tempo alla germinazione con dati censurati per intervallo
// Una frazione p dei semi puo' germinare; il tempo di germinazione segue una log-logistica:
// F(t) = 1 / (1 + (t / t50)^(-b)).  Chi non ha germinato a fine prova e' censurato a destra.
data {
  int<lower=1> K;                          // intervalli di osservazione
  vector<lower=0>[K] inizio;
  vector<lower=0>[K] fine;                 // per l'ultimo intervallo il valore e' ignorato
  array[K] int<lower=0> conteggio;         // semi germinati nell'intervallo
  int<lower=0, upper=1> ultimo_aperto;     // 1 se l'ultimo intervallo va da inizio a infinito
}
parameters {
  real<lower=0, upper=1> p;                // frazione germinabile
  real<lower=0> t50;                       // tempo mediano tra i semi germinabili (ore)
  real<lower=0> b;                         // pendenza
}
model {
  p ~ beta(1, 1);
  t50 ~ lognormal(log(100), 1);
  b ~ lognormal(log(5), 1);
  for (k in 1:K) {
    real F0 = inizio[k] > 0 ? inv_logit(b * (log(inizio[k]) - log(t50))) : 0;
    if (k == K && ultimo_aperto) {
      target += conteggio[k] * log1m(p * F0);              // non ancora germinati
    } else {
      real F1 = inv_logit(b * (log(fine[k]) - log(t50)));
      target += conteggio[k] * log(p * (F1 - F0) + 1e-12);
    }
  }
}
generated quantities {
  real t10 = t50 * pow(1.0 / 9, 1 / b);    // ore per il 10% dei germinabili
  real t90 = t50 * pow(9, 1 / b);          // ore per il 90% dei germinabili
}
