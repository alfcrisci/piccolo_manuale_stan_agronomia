# Capitolo 16: datasets::InsectSprays (controllo predittivo e LOO, sezioni 3-4).
# g = as.integer(spray): A = 1, ..., F = 6. I dati della sezione 5 sono gia' in
# dati/16_frumento_multiambiente.csv.
dat <- InsectSprays
dat$g <- as.integer(dat$spray)
scrivi(dat, "cap16_insectsprays.csv")
