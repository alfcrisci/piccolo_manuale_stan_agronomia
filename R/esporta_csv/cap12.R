# Capitolo 12: agridat::crowder.seeds con le colonne 0/1 di model.matrix(~ gen * extract)
library(agridat)
data(crowder.seeds)
dat <- crowder.seeds
X <- model.matrix(~ gen * extract, dat)[, -1]      # O75, cetriolo, interazione
colnames(X) <- c("genO75", "extractcucumber", "genO75_extractcucumber")
scrivi(data.frame(dat, X), "cap12_crowder_seeds.csv")
