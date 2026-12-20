// Capitolo 7 - Modello lineare generico: Y, matrice del disegno X, matrice dei contrasti K
// Traduzione in Stan del modello JAGS di statforbiology.com (Bayesian ANOVA models)
data {
  int<lower=1> N;            // osservazioni
  int<lower=1> P;            // colonne di X (la prima e' l'intercetta)
  int<lower=1> M;            // righe di K (medie o contrasti)
  vector[N] Y;
  matrix[N, P] X;
  matrix[M, P] K;
}
parameters {
  real<lower=0, upper=1e6> b0;   // intercetta positiva, come dunif(0, 1e6)
  vector[P - 1] b;               // altri effetti
  real<lower=0, upper=100> sigma;// come dunif(0, 100)
}
transformed parameters {
  vector[P] beta = append_row(b0, b);
}
model {
  // b0 e sigma: prior piatta data dai vincoli
  b ~ normal(0, 1000);           // JAGS dnorm(0, 1e-6): precisione -> sd = 1000
  Y ~ normal(X * beta, sigma);
}
generated quantities {
  vector[M] mu = K * beta;       // medie marginali (o contrasti) definite da K
}
