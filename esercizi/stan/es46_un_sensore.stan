// Esercizio 46 - Un solo sensore. Con una lettura per cella i dati identificano solo
// tau^2 + sigma^2: la divisione tra variabilita' vera e errore di misura la decide la prior su sigma.
// L'NNI latente e' integrato analiticamente (lettura ~ N(mu, sqrt(tau^2 + sigma^2))) e poi
// estratto nelle generated quantities: con il latente come parametro il campionatore incontra
// l'imbuto tra tau, sigma e i 100 valori di cella (E-BFMI < 0,3).
data {
  int<lower=1> C;
  vector[C] lettura;
  real<lower=0> sigma_dich;                        // errore dichiarato dello strumento
}
parameters {
  real mu;
  real<lower=0> tau;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0.85, 0.2);
  tau ~ normal(0, 0.15);
  sigma ~ lognormal(log(sigma_dich), 0.2);
  lettura ~ normal(mu, sqrt(square(tau) + square(sigma)));
}
generated quantities {
  vector[C] nni;                                   // NNI vero dato la lettura della cella
  {
    real w = square(tau) / (square(tau) + square(sigma));     // affidabilita' della lettura
    for (i in 1:C)
      nni[i] = normal_rng(mu + w * (lettura[i] - mu), sqrt(w) * sigma);
  }
}
