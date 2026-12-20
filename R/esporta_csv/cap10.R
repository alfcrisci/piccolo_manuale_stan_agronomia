# Capitolo 10: nlme::Oats (Yates, 1935), resa convertita in t/ha e indici per lo split-plot
data(Oats, package = "nlme")
dat <- as.data.frame(Oats)
dat$y <- dat$yield * 0.022417                  # t/ha
dat$a <- as.integer(factor(dat$Variety))       # parcella principale
dat$v <- as.integer(factor(dat$nitro))         # sub-parcella
dat$blk <- as.integer(factor(dat$Block))
dat$pp <- (dat$blk - 1) * 3 + dat$a            # numero della parcella principale
dat$Block <- as.character(dat$Block); dat$Variety <- as.character(dat$Variety)
scrivi(dat, "cap10_oats.csv")
