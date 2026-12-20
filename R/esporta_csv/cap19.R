# Capitolo 19: agridat::cochran.wireworms (quadrato latino 5 x 5); g = as.integer(trt): K, M, N, O, P
data(cochran.wireworms, package = "agridat")
dat <- cochran.wireworms
dat$g <- as.integer(dat$trt)
scrivi(dat, "cap19_wireworms.csv")
