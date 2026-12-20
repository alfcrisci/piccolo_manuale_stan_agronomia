# Capitolo 22: agridat::nass.wheat, Kansas 1866-2011 in t/ha, con la base B-spline del capitolo
# (splines::bs(year, df = 15, degree = 3, intercept = TRUE)) in colonne B1..B15
data(nass.wheat, package = "agridat")
dat <- subset(nass.wheat, state == "Kansas")
dat$y <- dat$yield * 0.06725
Bmat <- splines::bs(dat$year, df = 15, degree = 3, intercept = TRUE)
B <- as.data.frame(unclass(Bmat)[, 1:15]); names(B) <- paste0("B", 1:15)
scrivi(cbind(dat[, c("year", "yield", "y")], B), "cap22_kansas_base.csv")
