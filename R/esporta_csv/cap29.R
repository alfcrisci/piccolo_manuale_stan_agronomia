# Capitolo 29: agridat::acorsi.grayleafspot, con la correzione di Smithson e Verkuilen (y2)
# e gli indici 1..K di genotipo e ambiente come in R
library(agridat)
data(acorsi.grayleafspot)
dat <- acorsi.grayleafspot
n <- nrow(dat)
dat$y2 <- (dat$y * (n - 1) + 0.5) / n
dat$gen_i <- as.integer(dat$gen)
dat$env_i <- as.integer(dat$env)
scrivi(dat, "cap29_grayleafspot.csv")
