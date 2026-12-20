# Capitolo 7: statforbiology WinterWheat2002 (blocchi randomizzati) e WinterWheat (poliennale).
# Si esportano Y, la matrice del disegno X (model.matrix) e la matrice dei contrasti K di emmeans,
# gia' pronte per stan/07_anova_generica.stan.
library(emmeans); library(dplyr); library(statforbiology)
dataset <- getAgroData("WinterWheat2002") |>
  mutate(across(c(Block, Genotype), factor))
mod <- lm(Yield ~ Genotype + Block, data = dataset)
mm  <- emmeans(mod, ~ Genotype)
X <- model.matrix(mod)
K <- mm@linfct
scrivi(data.frame(dataset[, c("Plot", "Block", "Genotype", "Yield")], X, check.names = FALSE),
       "cap07_ww2002_X.csv")
scrivi(data.frame(etichetta = as.character(summary(mm)$Genotype), K, check.names = FALSE),
       "cap07_ww2002_K.csv")

dataset2 <- getAgroData("WinterWheat") |>
  mutate(across(c(Block, Genotype, Year), factor))
mod2 <- lm(Yield ~ Genotype * Year + Block:Year, data = dataset2)
mm2  <- emmeans(mod2, ~ Genotype:Year)
keep <- !is.na(coef(mod2))                 # colonne ridondanti (coefficiente NA) eliminate
X2 <- model.matrix(mod2)[, keep]
K2 <- mm2@linfct[, keep]
s2 <- summary(mm2)
scrivi(data.frame(Yield = dataset2$Yield, X2, check.names = FALSE), "cap07_ww_X.csv")
scrivi(data.frame(etichetta = paste(s2$Genotype, s2$Year, sep = ":"), K2, check.names = FALSE),
       "cap07_ww_K.csv")
