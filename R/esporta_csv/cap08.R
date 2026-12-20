# Capitolo 8: statforbiology WinterWheat2002, con gli indici di genotipo e blocco per Stan
library(dplyr); library(statforbiology)
dataset <- getAgroData("WinterWheat2002") |>
  mutate(across(c(Block, Genotype), factor))
dataset$g   <- as.integer(dataset$Genotype)   # ordine alfabetico dei livelli, come nel capitolo
dataset$blk <- as.integer(dataset$Block)
scrivi(as.data.frame(dataset), "cap08_ww2002.csv")
