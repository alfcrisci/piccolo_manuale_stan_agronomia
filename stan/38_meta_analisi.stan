// Capitolo 38 - Meta-analisi bayesiana a effetti casuali (agridat::omer.sorghum)
// stima_k ~ N(theta_k, se_k) ;  theta_k ~ N(mu, tau)   (il modello "eight schools")
data {
  int<lower=1> K;                          // prove (ambienti, articoli)
  vector[K] stima;                         // effetto stimato in ogni prova
  vector<lower=0>[K] se;                   // suo errore standard
}
parameters {
  real mu;                                 // effetto medio
  real<lower=0> tau;                       // eterogeneita' tra prove
  vector[K] z;
}
transformed parameters {
  vector[K] theta = mu + tau * z;          // effetto vero in ogni prova
}
model {
  mu ~ normal(0, 1);
  tau ~ normal(0, 0.5);
  z ~ std_normal();
  stima ~ normal(theta, se);
}
generated quantities {
  real p_positivo = mu > 0;
  real theta_nuova = normal_rng(mu, tau);  // effetto atteso in una prova futura
  real p_nuova_positiva = theta_nuova > 0;
}
