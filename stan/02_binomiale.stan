// Capitolo 2 - Germinazione di semi di Orobanche con due estratti (agridat::crowder.seeds)
// y_i ~ Binomiale(n_i, p[lotto_i])
data {
  int<lower=1> N;                          // numero di capsule Petri
  int<lower=1> L;                          // numero di gruppi (estratti)
  array[N] int<lower=1, upper=L> lotto;    // gruppo di ogni capsula
  array[N] int<lower=0> n;                 // semi per capsula
  array[N] int<lower=0> y;                 // semi germinati
  real<lower=0, upper=1> soglia;           // germinazione di riferimento
}
parameters {
  vector<lower=0, upper=1>[L] p;           // probabilita' di germinazione
}
model {
  p ~ beta(1, 1);                          // uniforme su (0, 1)
  y ~ binomial(n, p[lotto]);
}
generated quantities {
  real diff = p[2] - p[1];                 // differenza tra i gruppi
  real p_gruppo2_meglio = diff > 0;        // P(gruppo 2 > gruppo 1)
  real p_sopra_soglia = p[2] > soglia;     // P(gruppo 2 sopra la soglia)
}
