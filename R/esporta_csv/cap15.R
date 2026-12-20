# Capitolo 15: agridat::nass.wheat, Kansas dal 1970, resa convertita in t/ha
data(nass.wheat, package = "agridat")
dat <- subset(nass.wheat, state == "Kansas" & year >= 1970)
dat$y <- dat$yield * 0.06725
scrivi(dat, "cap15_kansas.csv")
