# Capitolo 36: agridat::scott.augmented. L'ordine dei genotipi è sort(unique(gen)) di R
# (ordinamento della locale, diverso da quello di Python): si esportano gli indici gen_i.
library(agridat)
data(scott.augmented)
dat <- scott.augmented
gen <- sort(unique(dat$gen))
testimone <- as.integer(tapply(dat$check, factor(dat$gen, gen), function(v) v[1] == "Y"))
dat$gen_i <- as.integer(factor(dat$gen, gen))
dat$blk_i <- as.integer(dat$block)
scrivi(dat, "cap36_scott_augmented.csv")
scrivi(data.frame(gen_i = seq_along(gen), gen = gen, testimone = testimone),
       "cap36_genotipi.csv")
