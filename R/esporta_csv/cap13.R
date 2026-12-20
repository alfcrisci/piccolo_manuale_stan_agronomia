# Capitolo 13: datasets::InsectSprays, con l'indice dell'insetticida per Stan (A = 1, ..., F = 6)
dat <- InsectSprays
dat$g <- as.integer(dat$spray)
scrivi(dat, "cap13_insectsprays.csv")
