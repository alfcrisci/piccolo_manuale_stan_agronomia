// Capitolo 37a - Risposta all'azoto di Mitscherlich, gerarchica tra luoghi-anni (agridat::engelstad.nitro)
// y = A_f - (A_f - B_f) * exp(-c_f * x)   A = plateau, B = resa senza azoto, c = velocita'
data {
  int<lower=1> N;
  int<lower=2> F;
  array[N] int<lower=1, upper=F> campo;
  vector<lower=0>[N] x;                    // azoto / 100 kg/ha
  vector[N] y;                             // resa (q/ha)
}
parameters {
  real A0;
  real B0;
  real lc0;
  vector<lower=0>[3] tau;
  matrix[3, F] z;
  real<lower=0> sigma;
}
transformed parameters {
  vector[F] A = A0 + tau[1] * z[1]';
  vector[F] Bv = B0 + tau[2] * z[2]';
  vector[F] c = exp(lc0 + tau[3] * z[3]');
}
model {
  A0 ~ normal(70, 30);
  B0 ~ normal(40, 30);
  lc0 ~ normal(log(1.5), 1);
  tau[1:2] ~ normal(0, 20);
  tau[3] ~ normal(0, 0.5);
  to_vector(z) ~ std_normal();
  sigma ~ exponential(0.2);
  y ~ normal(A[campo] - (A[campo] - Bv[campo]) .* exp(-c[campo] .* x), sigma);
}
generated quantities {
  vector[F] dose_95 = 100 * log(20) ./ c;  // kg N/ha per ottenere il 95% della risposta
  vector[N] log_lik;
  for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | A[campo[i]] - (A[campo[i]] - Bv[campo[i]]) * exp(-c[campo[i]] * x[i]), sigma);
}
