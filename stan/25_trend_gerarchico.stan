// Capitolo 25 - Trend gerarchico: una tendenza per stato, con trend medio comune (agridat::nass.wheat)
// y[l, t] = a_l + b_l * (t - t_med) + e ;  a_l ~ N(a0, tau_a) ;  b_l ~ N(b0, tau_b)
data {
  int<lower=1> N;
  int<lower=2> L;                          // localita'
  array[N] int<lower=1, upper=L> loc;
  vector[N] anno;
  vector[N] y;
}
transformed data {
  vector[N] tc = anno - mean(anno);
}
parameters {
  real a0;
  real b0;                                 // trend medio
  real<lower=0> tau_a;
  real<lower=0> tau_b;                     // quanto variano i trend tra localita'
  vector[L] z_a;
  vector[L] z_b;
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
  sigma ~ exponential(1);
  y ~ normal(a[loc] + b[loc] .* tc, sigma);
}
generated quantities {
  real p_trend_medio_positivo = b0 > 0;
  array[L] int trend_positivo;
  for (l in 1:L) trend_positivo[l] = b[l] > 0;
  real b_nuova = normal_rng(b0, tau_b);    // trend atteso in una nuova localita'
}
