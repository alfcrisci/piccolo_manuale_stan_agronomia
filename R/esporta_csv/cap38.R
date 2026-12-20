# Capitolo 38: agridat::omer.sorghum (18 genotipi, 6 ambienti, 4 repliche), dati grezzi.
# Lo script Python rifà il primo stadio (lm per ambiente e contrasto G13 - G01).
# Esportiamo anche la tabella delle stime del capitolo, per controllo.
library(agridat); library(dplyr)
data(omer.sorghum)
scrivi(omer.sorghum, "cap38_omer_sorghum.csv")
stime <- omer.sorghum |> group_by(env) |> group_modify(function(d, k) {
  m <- lm(yield / 1000 ~ gen + rep, data = d)
  ct <- emmeans::contrast(emmeans::emmeans(m, ~ gen),
                          list(G13_G01 = (levels(d$gen) == "G13") - (levels(d$gen) == "G01")))
  s <- summary(ct)
  data.frame(stima = s$estimate, se = s$SE)
})
scrivi(as.data.frame(stime), "cap38_stime_r.csv")
