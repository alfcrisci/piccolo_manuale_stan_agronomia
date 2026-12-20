// Capitolo 37b - Risposta all'azoto lineare-plateau, gerarchica tra luoghi-anni (agridat::engelstad.nitro)
// y = a_f + b_f * min(x, x0_f)
data {
  int<lower=1> N;
  int<lower=2> F;
  array[N] int<lower=1, upper=F> campo;
  vector<lower=0>[N] x;                    // azoto / 100 kg/ha
  vector[N] y;                             // resa (q/ha)
}
parameters {
  real a0;
  real lb0;
  real lx0;
  vector<lower=0>[3] tau;
  matrix[3, F] z;
  real<lower=0> sigma;
}
transformed parameters {
  vector[F] a = a0 + tau[1] * z[1]';
  vector[F] b = exp(lb0 + tau[2] * z[2]');      // pendenza positiva
  vector[F] x0 = exp(lx0 + tau[3] * z[3]');     // punto di rottura
}
model {
  a0 ~ normal(40, 30);
  lb0 ~ normal(log(20), 1);
  lx0 ~ normal(log(1.2), 0.5);
  tau[1] ~ normal(0, 20);
  tau[2:3] ~ normal(0, 0.5);
  to_vector(z) ~ std_normal();
  sigma ~ exponential(0.2);
  y ~ normal(a[campo] + b[campo] .* fmin(x, x0[campo]), sigma);
}
generated quantities {
  vector[F] plateau_kg = 100 * x0;
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | a[campo[i]] + b[campo[i]] * fmin(x[i], x0[campo[i]]), sigma);
}
