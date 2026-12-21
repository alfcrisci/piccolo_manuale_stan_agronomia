# Capitolo 40 - Confronto appaiato A/B/C sugli stessi dataset simulati
#   A: modello Stan del capitolo 6 (priors per la patata dolce: mu ~ N(30, 20), sigma ~ Exp(0,2))
#   B: stessa likelihood, priors ricalibrate (mu ~ N(4, 2), sigma ~ Exp(2))
#   C: test t unilaterale a varianza comune (p < 0,05)
# Ogni dataset è generato una sola volta e analizzato con le tre procedure.
# Uso, dalla cartella del progetto:  Rscript R/40_confronto_abc.R [M] [core]
# Scrive dati/40_confronto_abc.csv (una riga per dataset). Circa 15 minuti con 14 core e M = 400.

library(cmdstanr); library(parallel)

argomenti <- commandArgs(trailingOnly = TRUE)
M     <- if (length(argomenti) >= 1) as.integer(argomenti[1]) else 400   # dataset per numerosità
core  <- if (length(argomenti) >= 2) as.integer(argomenti[2]) else max(1, detectCores() - 2)
R     <- c(3, 4, 6, 8, 10, 12)
delta <- 0.3; sigma <- 0.31

# Compilare una volta sola, prima di avviare i processi paralleli
invisible(cmdstan_model("stan/06_anova_una_via.stan"))
invisible(cmdstan_model("stan/40_anova_ricalibrata.stan"))

# Tutti i dataset generati in anticipo, con un seme registrato
set.seed(2026)
piano <- expand.grid(s = seq_len(M), r = R)
piano$seme <- sample.int(1e8, nrow(piano))
dataset <- lapply(seq_len(nrow(piano)), function(i) {
  r <- piano$r[i]
  list(r = r, g = rep(1:2, each = r),
       y = c(rnorm(r, 4, sigma), rnorm(r, 4 + delta, sigma)))
})

analizza <- function(i) {
  d <- dataset[[i]]; seme <- piano$seme[i]
  stima <- function(modello) {
    fit <- tryCatch(modello$sample(data = list(N = 2 * d$r, J = 2, g = d$g, y = d$y),
                                   chains = 2, parallel_chains = 1, iter_warmup = 500,
                                   iter_sampling = 1000, seed = seme, refresh = 0,
                                   show_messages = FALSE, show_exceptions = FALSE),
                    error = function(e) NULL)
    if (is.null(fit)) return(c(ok = 0, prob = NA, med = NA, lo = NA, hi = NA,
                               div = NA, rhat = NA, ess = NA))
    dd <- as.vector(fit$draws("diff_vs_testimone"))
    s <- fit$summary(c("mu", "sigma"))
    c(ok = 1, prob = mean(dd > 0), med = median(dd),
      lo = unname(quantile(dd, 0.025)), hi = unname(quantile(dd, 0.975)),
      div = sum(fit$diagnostic_summary(quiet = TRUE)$num_divergent),
      rhat = max(s$rhat), ess = min(s$ess_bulk))
  }
  a <- stima(mA); b <- stima(mB)
  p_t <- t.test(d$y[d$g == 2], d$y[d$g == 1], alternative = "greater",
                var.equal = TRUE)$p.value
  c(i = i, setNames(a, paste0("A_", names(a))), setNames(b, paste0("B_", names(b))),
    C_p = p_t)
}

cl <- makeCluster(core)
clusterEvalQ(cl, {
  library(cmdstanr)
  mA <- cmdstan_model("stan/06_anova_una_via.stan")
  mB <- cmdstan_model("stan/40_anova_ricalibrata.stan")
  NULL
})
clusterExport(cl, c("dataset", "piano"))
tempo <- system.time(ris <- parLapply(cl, seq_len(nrow(piano)), analizza))
stopCluster(cl)

ris <- as.data.frame(do.call(rbind, ris))
ris <- cbind(piano[ris$i, c("r", "s", "seme")], ris[, -1])
ris$delta_vero <- delta
ris$A <- as.integer(ris$A_prob > 0.95)
ris$B <- as.integer(ris$B_prob > 0.95)
ris$C <- as.integer(ris$C_p < 0.05)
write.csv(ris, "dati/40_confronto_abc.csv", row.names = FALSE)
cat(sprintf("%d dataset, %d fit falliti, %.0f secondi con %d core\n", nrow(ris),
            sum(ris$A_ok == 0) + sum(ris$B_ok == 0), tempo["elapsed"], core))
print(aggregate(cbind(A, B, C) ~ r, data = ris, FUN = mean))
