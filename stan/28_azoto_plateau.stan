// Capitolo 28 - Risposta all'azoto quadratica-plateau in piu' siti e dose economicamente ottimale
// y = a + b x + c x^2 fino a x0 = -b / (2c), poi plateau;  x in centinaia di kg N/ha
data {
  int<lower=1> N;
  int<lower=2> S;                          // siti
  array[N] int<lower=1, upper=S> sito;
  vector<lower=0>[N] x;                    // azoto / 100
  vector[N] y;                             // resa (Mg/ha)
  real<lower=0> r;                         // rapporto prezzi: Mg di granella per 100 kg di N
}
parameters {
  real a0;
  real lb0;                                // log della pendenza iniziale media
  real lc0;                                // log della curvatura media (c < 0)
  vector<lower=0>[3] tau;                  // variabilita' tra siti di a, log b, log(-c)
  matrix[3, S] z;
  real<lower=0> sigma;
}
transformed parameters {
  vector[S] a = a0 + tau[1] * z[1]';
  vector[S] b = exp(lb0 + tau[2] * z[2]');
  vector[S] c = -exp(lc0 + tau[3] * z[3]');
  vector[S] x0 = -b ./ (2 * c);            // dose (x100) in cui inizia il plateau
}
model {
  vector[N] xm = fmin(x, x0[sito]);
  a0 ~ normal(8, 4);
  lb0 ~ normal(log(5), 0.7);               // 50 kg di granella per kg di N all'inizio
  lc0 ~ normal(log(2), 0.7);
  tau[1] ~ normal(0, 2);                   // le rese di base variano molto tra siti
  tau[2:3] ~ normal(0, 0.3);               // le forme delle curve meno
  to_vector(z) ~ std_normal();
  sigma ~ exponential(1);
  y ~ normal(a[sito] + b[sito] .* xm + c[sito] .* square(xm), sigma);
}
generated quantities {
  vector[S] plateau_kg = 100 * x0;
  vector[S] EONR_kg;                       // dose economicamente ottimale per sito
  for (s in 1:S) EONR_kg[s] = 100 * fmax(0, fmin((r - b[s]) / (2 * c[s]), x0[s]));
  real EONR_nuovo_sito;                    // per un sito non sperimentato
  {
    real bn = exp(lb0 + tau[2] * normal_rng(0, 1));
    real cn = -exp(lc0 + tau[3] * normal_rng(0, 1));
    EONR_nuovo_sito = 100 * fmax(0, fmin((r - bn) / (2 * cn), -bn / (2 * cn)));
  }
}
