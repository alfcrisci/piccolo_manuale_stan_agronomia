// Esercizio 25 - Trend gerarchico con errori AR(1) dentro ogni stato (dati in matrice stati x anni)
data {
  int<lower=2> L;
  int<lower=3> T;
  vector[T] anno;
  matrix[L, T] Y;
}
transformed data {
  vector[T] tc = anno - mean(anno);
}
parameters {
  real a0;
  real b0;
  real<lower=0> tau_a;
  real<lower=0> tau_b;
  vector[L] z_a;
  vector[L] z_b;
  real<lower=-1, upper=1> phi;
  real<lower=0> sigma;
}
transformed parameters {
  vector[L] a = a0 + tau_a * z_a;
  vector[L] b = b0 + tau_b * z_b;
}
model {
  a0 ~ normal(5, 5);
  b0 ~ normal(0, 0.2);
  tau_a ~ normal(0, 1);
  tau_b ~ normal(0, 0.05);
  z_a ~ std_normal();
  z_b ~ std_normal();
  phi ~ normal(0, 0.5);
  sigma ~ exponential(1);
  for (l in 1:L) {
    row_vector[T] m = to_row_vector(a[l] + b[l] * tc);
    Y[l, 1] ~ normal(m[1], sigma / sqrt(1 - square(phi)));
    Y[l, 2:T] ~ normal(m[2:T] + phi * (Y[l, 1:(T - 1)] - m[1:(T - 1)]), sigma);
  }
}
