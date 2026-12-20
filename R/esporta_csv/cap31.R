# Capitolo 31: agridat::beall.webworms, con gli indici 1..K di trattamento e blocco come in R
library(agridat)
data(beall.webworms)
dat <- beall.webworms
dat$trt_i <- as.integer(dat$trt)
dat$blk_i <- as.integer(dat$block)
scrivi(dat, "cap31_webworms.csv")
