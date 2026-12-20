# Capitolo 14: drc::S.alba (sostanza secca di senape bianca, bentazone e glifosate)
# erb = as.integer(Herbicide): 1 = Bentazone, 2 = Glyphosate
data(S.alba, package = "drc")
dat <- S.alba
dat$erb <- as.integer(dat$Herbicide)
scrivi(dat, "cap14_salba.csv")
