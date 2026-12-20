# Capitolo 34: agridat::minnesota.barley.yield + minnesota.barley.weather, 5 varietà 1927-1936,
# pioggia maggio-luglio per ambiente (località x anno), standardizzata come nel capitolo.
library(agridat); library(dplyr)
data(minnesota.barley.yield); data(minnesota.barley.weather)
varieta <- c("Glabron", "Manchuria", "Peatland", "Trebi", "Velvet")
pioggia <- minnesota.barley.weather |> filter(mo %in% 5:7) |>
  group_by(site, year) |> summarise(x = sum(precip), .groups = "drop")
dat <- minnesota.barley.yield |>
  filter(year >= 1927, year <= 1936, gen_name %in% varieta) |>
  inner_join(pioggia, by = c("site", "year")) |>
  mutate(y = yield * 0.0538,
         amb = factor(paste(site, year)), gen = factor(gen_name))
xe <- tapply(dat$x, dat$amb, mean); xe <- (xe - mean(xe)) / sd(xe)
dat$xs <- xe[as.character(dat$amb)]
dat$gen_i <- as.integer(dat$gen)
dat$amb_i <- as.integer(dat$amb)
scrivi(as.data.frame(dat), "cap34_orzo_pioggia.csv")
