// Capitolo 31 - Conteggi con molti zeri: Poisson zero-inflazionata (ZIP)
// con probabilita' theta il conteggio e' uno zero "strutturale", altrimenti Poisson(lambda)
data {
  int<lower=1> N;
  int<lower=2> J;                          // trattamenti
  int<lower=2> B;                          // blocchi
  array[N] int<lower=1, upper=J> trt;
  array[N] int<lower=1, upper=B> blk;
  array[N] int<lower=0> y;
  int<lower=0, upper=1> zi;                // 0 = Poisson, 1 = zero-inflazionata
}
parameters {
  vector[J] log_lambda;
  vector[B] z_b;
  real<lower=0> s_b;
  vector[J] logit_theta;                   // zeri in eccesso, per trattamento
}
transformed parameters {
  vector[B] u_b = s_b * z_b;
}
model {
  log_lambda ~ normal(0, 2);
  z_b ~ std_normal();
  s_b ~ normal(0, 0.5);
  logit_theta ~ normal(-1, 1.5);
  for (i in 1:N) {
    real eta = log_lambda[trt[i]] + u_b[blk[i]];
    if (zi == 0) {
      y[i] ~ poisson_log(eta);
    } else {
      real lt = logit_theta[trt[i]];
      if (y[i] == 0)
        target += log_sum_exp(log_inv_logit(lt), log1m_inv_logit(lt) + poisson_log_lpmf(0 | eta));
      else
        target += log1m_inv_logit(lt) + poisson_log_lpmf(y[i] | eta);
    }
  }
}
generated quantities {
  vector[J] theta = zi ? inv_logit(logit_theta) : rep_vector(0, J);
  vector[J] media_attesa = (1 - theta) .* exp(log_lambda);   // larve per unita', blocco medio
  vector[J] p_zero;                                           // quota di zeri prevista
  for (j in 1:J) p_zero[j] = theta[j] + (1 - theta[j]) * exp(-exp(log_lambda[j]));
  vector[N] log_lik;
  for (i in 1:N) {
    real eta = log_lambda[trt[i]] + u_b[blk[i]];
    real lt = logit_theta[trt[i]];
    if (zi == 0) log_lik[i] = poisson_log_lpmf(y[i] | eta);
    else if (y[i] == 0) log_lik[i] = log_sum_exp(log_inv_logit(lt), log1m_inv_logit(lt) + poisson_log_lpmf(0 | eta));
    else log_lik[i] = log1m_inv_logit(lt) + poisson_log_lpmf(y[i] | eta);
  }
}
