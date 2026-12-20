# Capitolo 24: agridat::nass.soybean, Illinois dal 1950, resa convertita in t/ha (x 0,06725)
data(nass.soybean, package = "agridat")
dat <- subset(nass.soybean, state == "Illinois" & year >= 1950)
dat$y <- dat$yield * 0.06725
scrivi(dat, "cap24_illinois.csv")
