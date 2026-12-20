# Capitolo 18: agridat::crowder.seeds; trt = interaction(gen, extract), indice come in Stan
# (1 = O73.bean, 2 = O75.bean, 3 = O73.cucumber, 4 = O75.cucumber)
data(crowder.seeds, package = "agridat")
dat <- crowder.seeds
dat$trt <- interaction(dat$gen, dat$extract)
dat$trt_num <- as.integer(dat$trt)
scrivi(dat, "cap18_crowder.csv")
