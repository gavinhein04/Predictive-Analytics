# -----------------------------------------------------------------------------
# Predictive Analytics Project
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# Setting Up
# -----------------------------------------------------------------------------
# Import libraries
library(car)            # For the `vif()` function
library(caret)          # For model fitting with the `train()` function
library(e1071)          # For SVC
library(gbm)            # For boosting
library(glmnet)         # For lasso and ridge
library(ipred)          # For bagging
library(lattice)        # For the `bwplot()` function
library(MASS)           # For stepwise selection
library(naivebayes)     # For Naive Bayes
library(pROC)           # For plotting the ROC curve
library(randomForest)   # For random forest
library(rpart.plot)     # For the `rpart.plot()` function
library(tidyverse)      # For data cleaning

# Set the seed for reproducibility
set.seed(1)

# Import original dataset
df <- read.csv("telco_customer_churn_df.csv", stringsAsFactors = TRUE)

# Convert "No internet service" and "No phone service" to "No" in order to remove linear dependence
collapse_no_service <- function(f) {
  if (!is.factor(f)) {
    return(f)
  }
  to_merge <- intersect(levels(f), c("No internet service", "No phone service"))
  if (length(to_merge) > 0 && "No" %in% levels(f)) {
    f <- fct_collapse(f, No = c("No", to_merge))
  }
  return(f)
}

# Perform data cleaning
df_clean <- df %>%
  select(-customerID) %>%
  rename(Gender = gender, Tenure = tenure) %>%
  mutate(
    Churn = fct_relevel(Churn, "Yes", "No"), 
    SeniorCitizen = as.factor(case_when(SeniorCitizen == 1 ~ "Yes", SeniorCitizen == 0 ~ "No")), 
    TotalCharges = replace_na(TotalCharges, 0), 
    across(-Churn, collapse_no_service)
  )

# Use 80/20 split for stratified train/test data
train_index <- createDataPartition(df_clean$Churn, p = 0.8, list = FALSE)
train_full <- df_clean[train_index, ]
test_full <- df_clean[-train_index, ]

# -----------------------------------------------------------------------------
# Data Version 1: Categorical Variables Encoded as Numeric Dummy Variables
# -----------------------------------------------------------------------------
# Convert train and test sets to design matrices
x_train_mat <- model.matrix(Churn ~ ., data = train_full)
x_test_mat <- model.matrix(Churn ~ ., data = test_full)

# Confirm that there are no linear combinations in the train design matrix
stopifnot(is.null(findLinearCombos(x_train_mat)$remove))

# Confirm that the train and test design matrices have the same columns in the same order
stopifnot(identical(colnames(x_train_mat), colnames(x_test_mat)))

# Remove the intercept and append the response variable
train_num <- data.frame(x_train_mat[, -1], Churn = train_full$Churn)
test_num  <- data.frame(x_test_mat[, -1], Churn = test_full$Churn)

# -----------------------------------------------------------------------------
# Data Version 2: Categorical Variables Encoded as Factors
# -----------------------------------------------------------------------------
# Get training and testing dataframes and vectors from the dataset instead of design matrices to keep categorical variables as factors
x_train_fac <- train_full %>% select(-Churn)
x_test_fac  <- test_full  %>% select(-Churn)
y_train_fac <- train_full$Churn
y_test_fac  <- test_full$Churn

# -----------------------------------------------------------------------------
# Set Up Cross-Validation and Model Evaluation
# -----------------------------------------------------------------------------
# Configure stratified folds for k-fold cross-validation
fold_num <- 10
folds <- createFolds(y_train_fac, k = fold_num, returnTrain = TRUE)

# Configure k-fold cross-validation and model evaluation
summary_fn <- function(data, lev = NULL, model = NULL) {
  c(twoClassSummary(data, lev, model), defaultSummary(data, lev, model))
}
tr_control <- trainControl(
  method = "cv", 
  number = fold_num, 
  index = folds, 
  classProbs = TRUE, 
  summaryFunction = summary_fn, 
  savePredictions = "final"
)

# -----------------------------------------------------------------------------
# 1) Logistic Regression
# -----------------------------------------------------------------------------
# Implement logistic regression
set.seed(1)
mod_logistic <- train(
  x = x_train_fac, 
  y = y_train_fac, 
  method = "glm", 
  family = "binomial", 
  trControl = tr_control, 
  metric = "ROC"
)
print(mod_logistic)
mod_logistic_results <- mod_logistic$results
aic_mod_logistic <- AIC(mod_logistic$finalModel)
vif_mod_logistic <- as.data.frame(vif(mod_logistic$finalModel))

# Implement logistic regression with the feature having the highest GVIF removed
x_train_fac_mod_logistic_1 <- subset(x_train_fac, select = -MonthlyCharges)
set.seed(1)
mod_logistic_1 <- train(
  x = x_train_fac_mod_logistic_1, 
  y = y_train_fac, 
  method = "glm", 
  family = "binomial", 
  trControl = tr_control, 
  metric = "ROC"
)
print(mod_logistic_1)
mod_logistic_1_results <- mod_logistic_1$results
aic_mod_logistic_1 <- AIC(mod_logistic_1$finalModel)
vif_mod_logistic_1 <- as.data.frame(vif(mod_logistic_1$finalModel))

# -----------------------------------------------------------------------------
# 2) Logistic Regression with Stepwise Feature Selection
# -----------------------------------------------------------------------------
# Implement logistic regression with stepwise selection
set.seed(1)
mod_stepwise <- train(
  x = x_train_fac, 
  y = y_train_fac, 
  method = "glmStepAIC", 
  family = "binomial", 
  direction = "both", 
  trControl = tr_control, 
  metric = "ROC", 
  trace = FALSE
)
print(mod_stepwise)
mod_stepwise_results <- mod_stepwise$results
aic_mod_stepwise <- AIC(mod_stepwise$finalModel)
vif_mod_stepwise <- as.data.frame(vif(mod_stepwise$finalModel))

# Implement logistic regression with stepwise selection with the feature having the highest GVIF removed
x_train_fac_mod_stepwise_1 <- subset(x_train_fac, select = -MonthlyCharges)
set.seed(1)
mod_stepwise_1 <- train(
  x = x_train_fac_mod_stepwise_1, 
  y = y_train_fac, 
  method = "glmStepAIC", 
  family = "binomial", 
  direction = "both", 
  trControl = tr_control, 
  metric = "ROC", 
  trace = FALSE
)
print(mod_stepwise_1)
mod_stepwise_1_results <- mod_stepwise_1$results
aic_mod_stepwise_1 <- AIC(mod_stepwise_1$finalModel)
vif_mod_stepwise_1 <- as.data.frame(vif(mod_stepwise_1$finalModel))

# -----------------------------------------------------------------------------
# 3) Naive Bayes
# -----------------------------------------------------------------------------
# Indicate tuning parameter value(s) to try
grid_nb <- expand.grid(
  adjust = c(0.5, 1, 1.5), 
  laplace = c(0, 0.5, 1), 
  usekernel = c(TRUE, FALSE)
)
# Implement Naive Bayes
set.seed(1)
mod_nb <- train(
  x = x_train_fac, 
  y = y_train_fac, 
  method = "naive_bayes", 
  trControl = tr_control, 
  tuneGrid = grid_nb, 
  metric = "ROC"
)
print(mod_nb)
mod_nb_results <- mod_nb$results
mod_nb_tables <- mod_nb$finalModel$tables

# -----------------------------------------------------------------------------
# 4) Lasso
# -----------------------------------------------------------------------------
# Indicate tuning parameter value(s) to try
grid_lasso <- expand.grid(
  alpha = 1, 
  lambda = 10^seq(-6, -3, length = 100)
)
# Implement lasso regression
set.seed(1)
mod_lasso <- train(
  Churn ~ .,  
  data = train_num, 
  method = "glmnet", 
  family = "binomial", 
  trControl = tr_control, 
  tuneGrid = grid_lasso, 
  preProcess = c("center", "scale"), 
  metric = "ROC"
)
print(mod_lasso)
mod_lasso_results <- mod_lasso$results

# -----------------------------------------------------------------------------
# 5) Ridge
# -----------------------------------------------------------------------------
# Indicate tuning parameter value(s) to try
grid_ridge <- expand.grid(
  alpha = 0, 
  lambda = 10^seq(-4, -1, length = 100)
)
# Implement ridge regression
set.seed(1)
mod_ridge <- train(
  Churn ~ .,  
  data = train_num, 
  method = "glmnet", 
  family = "binomial", 
  trControl = tr_control, 
  tuneGrid = grid_ridge, 
  preProcess = c("center", "scale"), 
  metric = "ROC"
)
print(mod_ridge)
mod_ridge_results <- mod_ridge$results

# -----------------------------------------------------------------------------
# 6) Decision Tree
# -----------------------------------------------------------------------------
# Indicate tuning parameter value(s) to try
grid_tree = expand.grid(
  cp = c(0, 0.0001, 0.001, 0.005, 0.01, 0.05, 0.1)
)
# Implement decision tree
set.seed(1)
mod_tree <- train(
  x = x_train_fac, 
  y = y_train_fac, 
  method = "rpart", 
  trControl = tr_control, 
  tuneGrid = grid_tree, 
  metric = "ROC"
)
print(mod_tree)
mod_tree_results <- mod_tree$results

# Plot the decision tree
rpart.plot(
  mod_tree$finalModel, 
  main = "Decision Tree"
)

# -----------------------------------------------------------------------------
# 7) Bagging
# -----------------------------------------------------------------------------
# Implement bagging
set.seed(1)
mod_bagging <- train(
  x = x_train_fac, 
  y = y_train_fac, 
  method = "treebag", 
  trControl = tr_control, 
  metric = "ROC"
)
print(mod_bagging)
mod_bagging_results <- mod_bagging$results

# -----------------------------------------------------------------------------
# 8) Random Forest
# -----------------------------------------------------------------------------
# Indicate tuning parameter value(s) to try
p <- ncol(x_train_fac)
grid_rf <- expand.grid(
  mtry = unique(round(c(2, sqrt(p)/2, sqrt(p), sqrt(p)*2, p/2)))
)
# Implement random forest
set.seed(1)
mod_rf <- train(
  x = x_train_fac, 
  y = y_train_fac, 
  method = "rf", 
  trControl = tr_control, 
  tuneGrid = grid_rf, 
  metric = "ROC"
)
print(mod_rf)
mod_rf_results <- mod_rf$results

# -----------------------------------------------------------------------------
# 9) Boosting
# -----------------------------------------------------------------------------
# Indicate tuning parameter value(s) to try
grid_boosting <- expand.grid(
  interaction.depth = c(1, 3, 5), 
  n.trees = c(100, 500, 1000), 
  shrinkage = c(0.01, 0.05, 0.1), 
  n.minobsinnode = 10
)
# Implement boosting
set.seed(1)
mod_boosting <- train(
  x = x_train_fac, 
  y = y_train_fac, 
  method = "gbm", 
  trControl = tr_control, 
  tuneGrid = grid_boosting, 
  metric = "ROC", 
  verbose = FALSE
)
print(mod_boosting)
mod_boosting_results <- mod_boosting$results

# -----------------------------------------------------------------------------
# 10) Support Vector Classifier
# -----------------------------------------------------------------------------
# Indicate tuning parameter value(s) to try
grid_svc <- expand.grid(
  cost = c(0.01, 0.1, 1, 10, 100)
)
# Implement Support Vector Classifier
set.seed(1)
mod_svc <- train(
  Churn ~ ., 
  data = train_num, 
  method = "svmLinear2", 
  trControl = tr_control, 
  tuneGrid = grid_svc, 
  preProcess = c("center", "scale"), 
  metric = "ROC"
)
print(mod_svc)
mod_svc_results <- mod_svc$results

# -----------------------------------------------------------------------------
# Consolidate and View Computed CV Metrics
# -----------------------------------------------------------------------------
# Define function for getting model results
get_mod_results_df <- function(mod, name) {
  data.frame(
    Method = name, 
    CV_AUC = mean(mod$resample$ROC), 
    CV_AUC_SD = sd(mod$resample$ROC), 
    CV_Accuracy = mean(mod$resample$Accuracy), 
    CV_Accuracy_SD = sd(mod$resample$Accuracy)
  )
}

models_list <- list(
  "Logistic (Full Model)" = mod_logistic, 
  "Logistic (Stepwise Model)" = mod_stepwise, 
  "Naive Bayes" = mod_nb, 
  "Lasso" = mod_lasso, 
  "Ridge" = mod_ridge, 
  "Decision Tree" = mod_tree, 
  "Bagging" = mod_bagging, 
  "Random Forest" = mod_rf, 
  "Boosting" = mod_boosting, 
  "SVC" = mod_svc
)
metrics_df <- imap_dfr(models_list, get_mod_results_df)

res <- resamples(list(
  Logistic_Full_Model = mod_logistic, 
  Logistic_Stepwise_Model = mod_stepwise, 
  Naive_Bayes = mod_nb, 
  Lasso = mod_lasso, 
  Ridge = mod_ridge, 
  Decision_Tree = mod_tree, 
  Bagging = mod_bagging, 
  Random_Forest = mod_rf, 
  Boosting = mod_boosting, 
  SVC = mod_svc
))
# View the five-number summary of the models' AUCs across the folds
summary(res, metric = "ROC")
bwplot(res, metric = "ROC")

# -----------------------------------------------------------------------------
# Determine the "Best" Model
# -----------------------------------------------------------------------------
# View the means of the differences in ROC between the models and across the folds
diffs <- diff(res)
# dotplot(diffs, metric = "ROC")
summary(diffs)
ROC_diffs <- summary(diffs)$table$ROC

metrics_df <- metrics_df %>% mutate(CV_AUC_SE = CV_AUC_SD / sqrt(fold_num))
best_row   <- metrics_df[which.max(metrics_df$CV_AUC), ]
best_method <- best_row$Method
method_names <- c("Logistic (Full Model)", "Logistic (Stepwise Model)", "Naive Bayes", 
                  "Lasso", "Ridge", "Decision Tree", "Bagging", "Random Forest", "Boosting", "SVC")
best_idx <- match(best_method, method_names)

best_p_values_vec_1 <- as.numeric(ROC_diffs[best_method, seq_len(best_idx - 1)])
best_p_values_vec_2 <- as.numeric(ROC_diffs[-(1:best_idx), best_method])
best_p_values_vec_combined <- c(best_vec_1, best_vec_2)

best_mean_diff_vec_1 <- as.numeric(ROC_diffs[seq_len(best_idx - 1), best_method])
best_mean_diff_vec_2 <- as.numeric(ROC_diffs[best_method, -(1:best_idx)])
best_mean_diff_vec_combined <- c(best_mean_diff_vec_1, best_mean_diff_vec_2)

best_metrics_df <- data.frame("Methods" = method_names[-best_idx], 
                              "P_Value" = best_p_values_vec_combined, 
                              "Mean_Difference" = best_mean_diff_vec_combined)
zero_true_diff <- best_metrics_df[best_metrics_df$P_Value > 0.05, ]

num_coef_mod_logistic <- length(coef(mod_logistic$finalModel))
num_coef_mod_stepwise <- length(coef(mod_stepwise$finalModel))
num_coef_mod_lasso <- length(coef(mod_lasso$finalModel, s = mod_lasso$bestTune$lambda))

# Using the one-standard-error rule (across model families) to determine the best model
auc_cutoff <- best_row$CV_AUC - best_row$CV_AUC_SE
candidates <- metrics_df %>% filter(CV_AUC >= auc_cutoff)
# Choose the candidate model that is the simplest.

# Logistic (stepwise) wins for its simplicity and interpretability.

# -----------------------------------------------------------------------------
# Make predictions using the chosen model and the test set
# -----------------------------------------------------------------------------
# # Rename the chosen model to `final_mod`
# final_mod <- mod_logistic_2
# 
# # Get predicted probabilities
# pred_prob_final_mod <- predict(
#   final_mod,
#   newdata = test_reduced,
#   type = "prob"
# )
# # Get predicted classes
# pred_class_final_mod <- factor(
#   ifelse(pred_prob_final_mod[, "Yes"] > 0.5, "Yes", "No"),
#   levels = levels(test_reduced$Churn)
# )
# 
# # Plot the test ROC curve
# roc_obj_final_mod <- roc(
#   response = test_reduced$Churn,
#   predictor = pred_prob_final_mod[, "Yes"],
#   levels = c("No", "Yes")
# )
# plot(roc_obj_final_mod, main = "Test ROC Curve", print.auc = TRUE)
# 
# # Get the test AUC
# auc_test_final_mod <- as.numeric(auc(roc_obj_final_mod))
# 
# # Create and show the confusion matrix
# cm_final_mod <- confusionMatrix(
#   data = pred_class_final_mod,
#   reference = test_reduced$Churn,
#   positive = "Yes"
# )
# cm_final_mod
# 
# # Get the test accuracy
# accuracy_test_final_mod <- as.numeric(cm_final_mod$overall['Accuracy'])

# # Get saved objects back into the environment
# load("my_workspace.RData")
