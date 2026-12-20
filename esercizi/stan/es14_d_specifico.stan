// Esercizio 14b - d specifico per erbicida, con log_lik. Dose-risposta log-logistica a 4 parametri (come drc::LL.4) per due erbicidi (drc::S.alba)
// f(x) = c + (d - c) / (1 + (x / e)^b)     e = ED50, b = pendenza
data {
  int<lower=1> N;
  int<lower=1> H;                          // numero di erbicidi
  array[N] int<lower=1, upper=H> erb;
  vector<lower=0>[N] dose;                 // g/ha (la dose 0 e' ammessa)
  vector[N] y;                             // sostanza secca (g/vaso)
}
parameters {
  vector<lower=0>[H] b;                    // pendenze
  real<lower=0> c;                         // asintoto inferiore (comune)
  vector<lower=0>[H] d;                    // ESERCIZIO: asintoto superiore per erbicida
  vector[H] log_e;                         // log(ED50)
  real<lower=0> sigma;
}
transformed parameters {
  vector[H] e = exp(log_e);
}
model {
  vector[N] f;
  for (i in 1:N)
    f[i] = c + (d[erb[i]] - c) / (1 + pow(dose[i] / e[erb[i]], b[erb[i]]));
  b ~ lognormal(0, 1);
  c ~ normal(0, 2);
  d ~ normal(5, 3);
  log_e ~ normal(log(50), 1.5);            // ED50 plausibile tra 2 e 1000 g/ha
  sigma ~ exponential(2);
  y ~ normal(f, sigma);
}
generated quantities {
  real potenza_relativa = e[2] / e[1];     // > 1: l'erbicida 1 e' piu' potente
  vector[H] ED90;                          // dose che riduce del 90% la differenza d - c
  for (h in 1:H) ED90[h] = e[h] * pow(9, 1 / b[h]);
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | c + (d[erb[i]] - c) / (1 + pow(dose[i] / e[erb[i]], b[erb[i]])), sigma);
}
