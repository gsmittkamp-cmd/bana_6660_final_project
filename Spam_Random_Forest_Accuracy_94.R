# Libraries ---------------------------------------------------------------

library(caret)
library(tidyverse)
library(mlba)


# Data prep ---------------------------------------------------------------

# Load Spambase and convert target to factor
spam <- mlba::Spambase %>%
  # Optionally drop biased / leakage-like features:
  # select(-c(george, W_650, W_857, W_415, W_85, W_1999, W_000)) %>%
  mutate(
    Spam = factor(
      Spam,
      levels = c(0, 1),
      labels = c("No", "Yes")
    )
  )


# Train / holdout split ---------------------------------------------------

set.seed(1)
idx <- sample(nrow(spam), 0.6 * nrow(spam))

train.df   <- spam[idx, ]
holdout.df <- spam[-idx, ]


# Random forest model -----------------------------------------------------

set.seed(1)

rf_model <- train(
  Spam ~ .,
  data      = train.df,
  method    = "rf",
  trControl = trainControl(method = "cv", number = 5)
)


# Holdout performance (confusion matrix) ----------------------------------

rf.pred <- predict(rf_model, newdata = holdout.df)

cm <- confusionMatrix(rf.pred, holdout.df$Spam)
cm   # prints accuracy, sensitivity, specificity, etc.


# Variable importance + top predictors ------------------------------------

imp <- varImp(rf_model)

# Turn importance into a tibble and sort by importance
imp_df <- imp$importance %>%
  rownames_to_column("feature") %>%
  arrange(desc(Overall))

# Take the top 12 most important predictors
top12 <- imp_df$feature[1:12]

# Reduced dataset with only top 12 predictors + target
spam_12 <- spam %>%
  select(all_of(top12), Spam)


# Notes on some awkward column names --------------------------------------
# In the MLBA Spambase dataset, some character-frequency variables get
# renamed by R into things like C..1, C..3, etc.
# Rough mapping for reference (exact names depend on import):
#
#   C..3  ≈ char_freq_!   # frequency of "!" characters
#   C..4  ≈ char_freq_$   # frequency of "$" characters
#   C..1  ≈ char_freq_(   # frequency of "(" characters
#
# Original UCI Spambase docs describe these as:
#   char_freq_!  : percentage of characters that are "!"
#   char_freq_$  : percentage of characters that are "$"
#   char_freq_#  : percentage of characters that are "#", etc.