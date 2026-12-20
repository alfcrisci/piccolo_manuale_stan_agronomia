# Capitolo 25: agridat::nass.wheat, 6 stati delle Grandi Pianure dal 1980, resa in t/ha;
# loc = as.integer(factor(state)) (ordine alfabetico, come nel capitolo)
data(nass.wheat, package = "agridat")
stati <- c("Colorado", "Kansas", "Montana", "Nebraska", "Oklahoma", "South Dakota")
dat <- subset(nass.wheat, state %in% stati & year >= 1980)
dat$state <- factor(dat$state)
dat$y <- dat$yield * 0.06725
dat$loc <- as.integer(dat$state)
scrivi(dat, "cap25_pianure.csv")
