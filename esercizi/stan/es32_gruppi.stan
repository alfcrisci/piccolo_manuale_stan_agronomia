// Esercizio 32 - Tempo alla germinazione per piu' gruppi (specie x temperatura), drc::germination
data {
  int<lower=1> K;                          // righe (intervalli)
  int<lower=1> Q;                          // gruppi
  array[K] int<lower=1, upper=Q> gruppo;
  vector<lower=0>[K] inizio;
  vector<lower=0>[K] fine;
  array[K] int<lower=0> conteggio;
  array[K] int<lower=0, upper=1> aperto;   // 1 = intervallo da inizio a infinito
}
parameters {
  vector<lower=0, upper=1>[Q] p;
  vector<lower=0>[Q] t50;
  vector<lower=0>[Q] b;
}
model {
  p ~ beta(1, 1);
  t50 ~ lognormal(log(5), 1.5);
  b ~ lognormal(log(3), 1);
  for (k in 1:K) {
    int q = gruppo[k];
    real F0 = inizio[k] > 0 ? inv_logit(b[q] * (log(inizio[k]) - log(t50[q]))) : 0;
    if (aperto[k]) {
      target += conteggio[k] * log1m(p[q] * F0);
    } else {
      real F1 = inv_logit(b[q] * (log(fine[k]) - log(t50[q])));
      target += conteggio[k] * log(p[q] * (F1 - F0) + 1e-12);
    }
  }
}
