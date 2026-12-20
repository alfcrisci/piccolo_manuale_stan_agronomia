# Capitolo 5: agridat::lasrosas.corn 1999, resa e matrice delle covariate gia' pronta per Stan
# (azoto e bv standardizzati, topografia come tre colonne 0/1 con riferimento E)
library(agridat)
data(lasrosas.corn)
dat <- subset(lasrosas.corn, year == 1999)
dat$topo <- factor(dat$topo)
X <- cbind(azoto = as.vector(scale(dat$nitro)),
           bv    = as.vector(scale(dat$bv)),
           model.matrix(~ topo, dat)[, -1])
scrivi(data.frame(yield = dat$yield, nitro = dat$nitro, bv = dat$bv, topo = dat$topo, X),
       "cap05_lasrosas_X.csv")
