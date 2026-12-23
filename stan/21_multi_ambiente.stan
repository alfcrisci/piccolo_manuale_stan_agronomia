// Capitolo 21 - Prove multi-ambiente: genotipo fisso; ambiente, genotipo x ambiente e blocco casuali;
// varianza residua diversa per ogni ambiente (agricolae::plrv).
// Medie d'ambiente in forma centrata (ogni ambiente ha 84 dati, quindi la sua media
// e' ben stimata) e scarti dei genotipi a somma zero: le 28 medie non scivolano
// insieme agli effetti d'ambiente e il campionatore non si blocca sul treedepth.
data {
  int<lower=1> N;
  int<lower=2> G;                          // genotipi
  int<lower=2> A;                          // ambienti
  int<lower=2> R;                          // blocchi per ambiente
  array[N] int<lower=1, upper=G> gen;
  array[N] int<lower=1, upper=A> anno;     // indice dell'ambiente
  array[N] int<lower=1, upper=R> blk;
  vector[N] y;
}
parameters {
  real mu0;                                // media generale
  sum_to_zero_vector[G] eff_g;             // scarti dei genotipi dalla media (somma zero)
  vector[A] m_a;                           // media di ogni ambiente (forma centrata)
  matrix[G, A] z_ga;
  matrix[R, A] z_b;
  real<lower=0> s_a;                       // ambienti
  real<lower=0> s_ga;                      // interazione genotipo x ambiente
  real<lower=0> s_b;                       // blocchi entro ambiente
  vector[A] log_sigma;                     // log sd residua per ambiente
  real mu_ls;                              // media dei log sd
  real<lower=0> tau_ls;                    // quanto variano le sd residue tra ambienti
}
transformed parameters {
  vector[G] mu = mu0 + eff_g;              // medie dei genotipi
  matrix[G, A] u_ga = s_ga * z_ga;
  matrix[R, A] u_b = s_b * z_b;
  vector[A] sigma = exp(log_sigma);
}
model {
  vector[N] m;
  for (i in 1:N)
    m[i] = m_a[anno[i]] + eff_g[gen[i]] + u_ga[gen[i], anno[i]] + u_b[blk[i], anno[i]];
  mu0 ~ normal(30, 20);                    // t/ha di patata
  eff_g ~ normal(0, 10);
  m_a ~ normal(mu0, s_a);
  to_vector(z_ga) ~ std_normal();
  to_vector(z_b) ~ std_normal();
  s_a ~ normal(0, 20);
  s_ga ~ normal(0, 10);
  s_b ~ normal(0, 5);
  mu_ls ~ normal(log(5), 1);
  tau_ls ~ normal(0, 0.5);
  log_sigma ~ normal(mu_ls, tau_ls);
  y ~ normal(m, sigma[anno]);
}
generated quantities {
  // quota di varianza genotipo x ambiente rispetto alla variabilita' genetica totale
  real rapporto_GA_G = square(s_ga) / variance(mu);
}
