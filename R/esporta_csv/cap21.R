# Capitolo 21: agricolae::plrv (28 cloni x 6 ambienti x 3 repliche).
# gen = as.integer(Genotype), amb = as.integer(Locality): indici come nel capitolo
data(plrv, package = "agricolae")
dat <- plrv
dat$gen <- as.integer(dat$Genotype)
dat$amb <- as.integer(dat$Locality)
scrivi(dat, "cap21_plrv.csv")
