# Capitolo 23: agridat::nass.corn, Iowa 1866-2011, resa convertita in t/ha (x 0,06277)
data(nass.corn, package = "agridat")
dat <- subset(nass.corn, state == "Iowa")
dat$y <- dat$yield * 0.06277
scrivi(dat, "cap23_iowa.csv")
