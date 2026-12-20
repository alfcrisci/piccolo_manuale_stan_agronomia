# Capitolo 37: agridat::engelstad.nitro, campo = località x anno (indici 1..10 come in R), x = N/100
library(agridat)
data(engelstad.nitro)
dat <- engelstad.nitro
dat$campo <- factor(paste(dat$loc, dat$year)); dat$x <- dat$nitro / 100
dat$campo_i <- as.integer(dat$campo)
scrivi(dat, "cap37_engelstad.csv")
