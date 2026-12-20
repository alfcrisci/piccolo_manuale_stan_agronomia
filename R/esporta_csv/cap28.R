# Capitolo 28: agridat::hernandez.nitrogen, con l'indice 1..S del sito come in R
library(agridat)
data(hernandez.nitrogen)
dat <- hernandez.nitrogen
dat$sito <- as.integer(dat$site)
scrivi(dat, "cap28_hernandez.csv")
