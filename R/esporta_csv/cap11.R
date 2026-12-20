# Capitolo 11: agridat::engelstad.nitro, parte lineare (azoto <= 134 kg/ha), campo = localita' x anno
library(agridat)
data(engelstad.nitro)
dat <- subset(engelstad.nitro, nitro <= 134)
dat$campo <- factor(paste(dat$loc, dat$year))
dat$x <- dat$nitro / 100                       # centinaia di kg/ha
dat$campo_id <- as.integer(dat$campo)          # ordine alfabetico dei livelli, come in R
dat$campo <- as.character(dat$campo)
scrivi(dat, "cap11_engelstad.csv")
