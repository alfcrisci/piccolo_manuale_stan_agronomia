# Capitolo 17: agridat::pederson.lettuce.repeated in forma di matrice piante x giorni
# (stesso ordine di tapply del capitolo); trt_num = as.integer(factor(trt)): T1 = 1, T2 = 2, T3 = 3
data(pederson.lettuce.repeated, package = "agridat")
dat <- pederson.lettuce.repeated
Y <- tapply(dat$weight, list(dat$plant, dat$day), mean)
trt <- tapply(as.character(dat$trt), dat$plant, unique)
larga <- data.frame(plant = rownames(Y), trt = trt, trt_num = as.integer(factor(trt)), Y,
                    check.names = FALSE)
scrivi(larga, "cap17_lattuga_larga.csv")
scrivi(dat, "cap17_lattuga.csv")
