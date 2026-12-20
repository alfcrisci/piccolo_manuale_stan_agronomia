// Capitolo 46 - Fusione di sensori: tre strumenti misurano lo stesso indice di nutrizione azotata (NNI).
// Il sensore 1 e' il riferimento (scostamento 0, guadagno 1); gli altri hanno scostamento e guadagno.
// Calibrazione scritta attorno alla media del campo:
//   lettura = mu + d_s + k_s * (NNI_i - mu) + errore,   errore ~ N(0, sigma_s)
// cosi' scostamento e guadagno non sono quasi collineari (lo sarebbero con a_s + k_s * NNI_i,
// perche' NNI varia poco attorno a 0,8).
data {
  int<lower=1> C;                                  // celle
  int<lower=2> S;                                  // sensori (il primo e' il riferimento)
  int<lower=1> M;                                  // letture
  array[M] int<lower=1, upper=C> cella;
  array[M] int<lower=1, upper=S> sensore;
  vector[M] lettura;
  real<lower=0> sigma_rif;                         // errore dichiarato del sensore di riferimento
}
parameters {
  real mu;                                         // NNI medio del campo
  real<lower=0> tau;                               // variabilita' vera tra celle
  vector[C] z;
  vector[S - 1] d;                                 // scostamento dei sensori 2..S alla media del campo
  vector<lower=0>[S - 1] k;                        // guadagno dei sensori 2..S
  vector<lower=0>[S] sigma;                        // errore di misura di ogni sensore
}
transformed parameters {
  vector[C] nni = mu + tau * z;                    // NNI vero (latente) di ogni cella
}
model {
  vector[S] dd = append_row(0, d);
  vector[S] kk = append_row(1, k);
  mu ~ normal(0.85, 0.2);
  tau ~ normal(0, 0.15);
  z ~ std_normal();
  d ~ normal(0, 0.12);
  k ~ normal(1, 0.15);
  sigma[1] ~ lognormal(log(sigma_rif), 0.2);       // scheda di taratura dello strumento
  sigma[2:S] ~ lognormal(log(0.05), 0.5);
  lettura ~ normal(mu + dd[sensore] + kk[sensore] .* (tau * z[cella]), sigma[sensore]);
}
generated quantities {
  // scostamento a NNI = 0, nella forma lettura = a_s + k_s * NNI
  vector[S - 1] a = d + mu * (1 - k);
  vector[M] log_lik;
  {
    vector[S] dd = append_row(0, d);
    vector[S] kk = append_row(1, k);
    for (m in 1:M)
      log_lik[m] = normal_lpdf(lettura[m] | mu + dd[sensore[m]] + kk[sensore[m]] * tau * z[cella[m]],
                               sigma[sensore[m]]);
  }
}
