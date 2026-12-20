# Capitolo 27: agridat::gilmour.serpentine, con gli indici 1..K di genotipo e replica come in R
library(agridat)
data(gilmour.serpentine)
dat <- gilmour.serpentine
dat$gen_i <- as.integer(dat$gen)
dat$rep_i <- as.integer(dat$rep)
scrivi(dat, "cap27_serpentine.csv")
