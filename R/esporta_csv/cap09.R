# Capitolo 9: agridat::omer.sorghum, ambiente E6, resa in t/ha, con indici di genotipo e blocco
library(agridat)
data(omer.sorghum)
dat <- droplevels(subset(omer.sorghum, env == "E6"))
dat$y <- dat$yield / 1000                     # da kg/ha a t/ha
dat$g   <- as.integer(dat$gen)
dat$blk <- as.integer(dat$rep)
scrivi(dat, "cap09_omer_sorghum_E6.csv")
