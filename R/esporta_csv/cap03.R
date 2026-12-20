# Capitolo 3: agridat::nass.corn, Iowa dal 1960, resa convertita in t/ha
library(agridat)
data(nass.corn)
dat <- subset(nass.corn, state == "Iowa" & year >= 1960)
dat$y <- dat$yield * 0.06277                       # da bushel/acro a t/ha
scrivi(dat, "cap03_nass_corn_iowa.csv")
