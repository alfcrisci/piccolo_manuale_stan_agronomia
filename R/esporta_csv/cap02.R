# Capitolo 2: agridat::crowder.seeds (21 capsule, estratto bean/cucumber)
library(agridat)
data(crowder.seeds)
dat <- crowder.seeds
dat$lotto <- as.integer(dat$extract)   # 1 = bean, 2 = cucumber (ordine dei livelli in R)
scrivi(dat, "cap02_crowder_seeds.csv")
