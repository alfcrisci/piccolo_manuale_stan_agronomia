# Capitolo 6: agricolae::sweetpotato, 4 trattamenti virali x 3 repliche
library(agricolae)
data(sweetpotato)
dat <- sweetpotato
dat$virus <- factor(dat$virus, levels = c("oo", "cc", "fc", "ff"))   # le sane come riferimento
dat$g <- as.integer(dat$virus)                                      # 1 = oo, 2 = cc, 3 = fc, 4 = ff
scrivi(dat, "cap06_sweetpotato.csv")
