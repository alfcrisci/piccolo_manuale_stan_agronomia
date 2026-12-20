# Capitolo 35: agridat::john.alpha, con blk = interaction(rep, block) e indici 1..K come in R
library(agridat)
data(john.alpha)
dat <- john.alpha
dat$blk <- interaction(dat$rep, dat$block, drop = TRUE)    # 18 blocchi
dat$gen_i <- as.integer(dat$gen)
dat$rep_i <- as.integer(dat$rep)
dat$blk_i <- as.integer(dat$blk)
scrivi(dat, "cap35_john_alpha.csv")
