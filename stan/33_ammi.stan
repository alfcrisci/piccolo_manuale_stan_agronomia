// Capitolo 33 - AMMI bayesiano a un termine moltiplicativo (agricolae::plrv, medie clone x ambiente)
// y_ge = mu + a_g + b_e + lambda * alpha_g * gamma_e + e
// alpha e gamma: vettori a somma zero e lunghezza 1; il segno e' fissato con gamma_1 > 0
data {
  int<lower=1> N;
  int<lower=2> G;
  int<lower=3> E;
  array[N] int<lower=1, upper=G> gen;
  array[N] int<lower=1, upper=E> amb;
  vector[N] y;
}
parameters {
  real mu;
  sum_to_zero_vector[G] a;                 // effetti principali dei genotipi
  sum_to_zero_vector[E] b;                 // effetti principali degli ambienti
  real<lower=0> lambda;                    // ampiezza dell'interazione (valore singolare)
  sum_to_zero_vector[G] alpha_raw;
  real<lower=0> g1;                        // primo elemento di gamma: fissa il segno
  vector[E - 2] g_mid;
  real<lower=0> sigma;
}
transformed parameters {
  vector[E] gamma_raw = append_row(append_row(g1, g_mid), -(g1 + sum(g_mid)));
  vector[G] alpha = alpha_raw / norm2(alpha_raw);
  vector[E] gamma = gamma_raw / norm2(gamma_raw);
}
model {
  mu ~ normal(30, 20);
  a ~ normal(0, 10);
  b ~ normal(0, 20);
  lambda ~ normal(0, 50);
  alpha_raw ~ std_normal();
  g1 ~ std_normal();
  g_mid ~ std_normal();
  sigma ~ exponential(0.2);
  y ~ normal(mu + a[gen] + b[amb] + lambda * alpha[gen] .* gamma[amb], sigma);
}
generated quantities {
  vector[G] pc1_gen = sqrt(lambda) * alpha;    // coordinate per il biplot
  vector[E] pc1_amb = sqrt(lambda) * gamma;
  vector[G] stabilita = abs(pc1_gen);          // vicino a 0 = genotipo stabile
}
