# Capitolo 20: drc::spinach, solo bentazone (3 saggi, CURVE = 1, 2, 3)
data(spinach, package = "drc")
dat <- subset(spinach, HERBICIDE == "bentazon")
scrivi(dat, "cap20_spinach.csv")
