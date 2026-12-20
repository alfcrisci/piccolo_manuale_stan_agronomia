# Capitolo 39: agridat::lasrosas.corn, anni 1999 e 2001 (stesse righe e stesso ordine del capitolo).
# Il piccolo campione del 2001 (una riga ogni 25) si estrae in Python con lo stesso passo.
library(agridat)
data(lasrosas.corn)
d <- subset(lasrosas.corn, year %in% c(1999, 2001))
scrivi(d[, c("year", "lat", "long", "yield", "nitro", "topo", "bv", "rep", "nf")],
       "cap39_lasrosas.csv")
