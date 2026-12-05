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
library(kableExtra)     # For saving table output
library(knitr)          # For saving table output
library(lattice)        # For the `bwplot()` function
library(MASS)           # For stepwise selection
library(naivebayes)     # For Naive Bayes
library(pROC)           # For plotting the ROC curve
library(randomForest)   # For random forest
library(recipes)        # For the `recipe` function
library(rpart.plot)     # For the `rpart.plot()` function
library(tidyverse)      # For data cleaning

# Set the seed for reproducibility
set.seed(1)

# Import original dataset
df <- read.csv("telco_customer_churn_df.csv", stringsAsFactors = TRUE)

# Check for NAs in each column
check_nas <- colSums(is.na(df))

# Check found NAs
df %>% 
  filter(is.na(TotalCharges)) %>%
  select(TotalCharges, MonthlyCharges, tenure, Churn)

# Check the distribution of `Churn`
ggplot(df, aes(x = Churn)) + 
  geom_bar(fill = "steelblue") + 
  geom_text(stat = "count", aes(label = after_stat(count)), vjust = 1.5, color = "white") + 
  labs(title = "Churn Distribution", x = "Churn", y = "Count")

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
# Data Version 1: Categorical Variables Encoded as Factors
# -----------------------------------------------------------------------------
# Get training and testing dataframes and vectors from the dataset instead of design matrices to keep categorical variables as factors
x_train_fac <- train_full %>% select(-Churn)
x_test_fac  <- test_full  %>% select(-Churn)
y_train_fac <- train_full$Churn
y_test_fac  <- test_full$Churn

# -----------------------------------------------------------------------------
# Data Version 2: Categorical Variables One-Hot Encoded
# -----------------------------------------------------------------------------
# Center and scale numeric variables only, and one-hot encode factors
rec <- recipe(Churn ~ ., data = train_full) %>%
  step_normalize(Tenure, MonthlyCharges, TotalCharges) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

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
  rec, 
  data = train_full, 
  method = "glmnet", 
  family = "binomial", 
  trControl = tr_control, 
  tuneGrid = grid_lasso, 
  metric = "ROC", 
  standardize = FALSE
)
print(mod_lasso)
mod_lasso_results <- mod_lasso$results
plot(mod_lasso)
mod_lasso_best_lambda <- mod_lasso$bestTune$lambda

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
  rec, 
  data = train_full, 
  method = "glmnet", 
  family = "binomial", 
  trControl = tr_control, 
  tuneGrid = grid_ridge, 
  metric = "ROC", 
  standardize = FALSE
)
print(mod_ridge)
mod_ridge_results <- mod_ridge$results
plot(mod_ridge)
mod_ridge_best_lambda <- mod_ridge$bestTune$lambda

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
  rec, 
  data = train_full, 
  method = "svmLinear2", 
  trControl = tr_control, 
  tuneGrid = grid_svc, 
  metric = "ROC", 
  scale = FALSE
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
all_metrics_df <- imap_dfr(models_list, get_mod_results_df)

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
bwplot(res, metric = "ROC")   # Figure 1 in the report

# -----------------------------------------------------------------------------
# Determine the "Best" Model
# -----------------------------------------------------------------------------
# View the means of the differences in AUC between the models and across the folds
diffs <- diff(res, adjustment = "none")
# dotplot(diffs, metric = "ROC")
summary(diffs)

ROC_diffs_raw <- summary(diffs)$table$ROC
ROC_diffs <- matrix(
  as.numeric(ROC_diffs_raw),
  nrow = nrow(ROC_diffs_raw),
  dimnames = dimnames(ROC_diffs_raw)
)
all_metrics_df <- all_metrics_df %>% mutate(CV_AUC_SE = CV_AUC_SD / sqrt(fold_num))

# Save table output for report
all_metrics_df_filtered <- all_metrics_df %>%
  select(Method, CV_AUC, CV_AUC_SD) %>%
  mutate(across(where(is.numeric), ~ round(.x, digits = 4))) %>%
  arrange(desc(CV_AUC))
tab_2 <- kable(all_metrics_df_filtered, format = "latex", booktabs = TRUE)
cat(tab_2, file = "table_2.tex")

best_row <- all_metrics_df[which.max(all_metrics_df$CV_AUC), ]
best_method <- best_row$Method
method_names <- c("Logistic (Full Model)", "Logistic (Stepwise Model)", "Naive Bayes",
                  "Lasso", "Ridge", "Decision Tree", "Bagging", "Random Forest", "Boosting", "SVC")
best_idx <- match(best_method, method_names)
other_idx <- setdiff(seq_along(method_names), best_idx)

# Extract the p-values and mean differences from `summary(diffs)`
p_vals <- sapply(other_idx, function(j) if (j < best_idx) ROC_diffs[best_idx, j] else ROC_diffs[j, best_idx])
mean_diff <- sapply(other_idx, function(j) if (j < best_idx) -ROC_diffs[j, best_idx] else ROC_diffs[best_idx, j])

best_metrics_df <- data.frame(
  Method = method_names[other_idx],
  P_Value = p_vals,
  Mean_Difference_Best_Minus_Other = mean_diff
)
best_metrics_df$P_Adj <- p.adjust(best_metrics_df$P_Value, method = "bonferroni")

# Save table output for report
best_metrics_df_filtered <- best_metrics_df %>%
  select(Method, P_Adj) %>%
  mutate(across(where(is.numeric), ~ round(.x, digits = 4))) %>%
  arrange(desc(P_Adj))
tab_3 <- kable(best_metrics_df_filtered, format = "latex", booktabs = TRUE)
cat(tab_3, file = "table_3.tex")

candidates_zero_true_diff <- best_metrics_df[best_metrics_df$P_Adj > 0.05, ]

# Find the candidate models in which we lack evidence suggesting a difference in model performance from the "best" model
zero_true_diff_methods <- union(best_method, candidates_zero_true_diff$Method)

# Find the variables that are in the logistic and stepwise models
vars <- names(x_train_fac)
n_vars_logistic <- length(attr(terms(mod_logistic$finalModel), "term.labels"))
n_vars_stepwise <- length(attr(terms(mod_stepwise$finalModel), "term.labels"))

# Find variables with at least one nonzero coefficient for lasso and ridge
vars_used_glmnet <- function(mod) {
  cf <- as.matrix(coef(mod$finalModel, s = mod$bestTune$lambda))
  nz <- setdiff(rownames(cf)[cf[, 1] != 0], "(Intercept)")
  sum(sapply(vars, function(v) any(nz == v | startsWith(nz, paste0(v, "_")))))
}
n_vars_lasso <- vars_used_glmnet(mod_lasso)
n_vars_ridge <- vars_used_glmnet(mod_ridge)

# Find variables that stepwise dropped
kept_stepwise <- attr(terms(mod_stepwise$finalModel), "term.labels")
dropped_stepwise <- setdiff(vars, kept_stepwise)

# Find variables that lasso dropped
vars_dropped_glmnet <- function(mod) {
  cf <- as.matrix(coef(mod$finalModel, s = mod$bestTune$lambda))
  nz <- setdiff(rownames(cf)[cf[, 1] != 0], "(Intercept)")
  used <- sapply(vars, function(v) any(nz == v | startsWith(nz, paste0(v, "_"))))
  vars[!used]
}
dropped_lasso <- vars_dropped_glmnet(mod_lasso)

# Rank all models by interpretability
interpretability_rank <- data.frame("Rank" = c(2, 1, 2, 1, 1, 3, 4, 4, 4, 3), 
                                    "Method" = method_names, 
                                    "Num_Vars" = c(n_vars_logistic, n_vars_stepwise, NA, n_vars_lasso, n_vars_ridge, rep(NA, 5)))
# Find the most interpretable models of the final candidate models
final_candidates_df <- interpretability_rank %>% filter(Method %in% zero_true_diff_methods, Rank == 1)

# Check if models besides logistic (full), logistic (stepwise), lasso, and ridge remain in the running
stopifnot(!anyNA(final_candidates_df$Num_Vars))

# If the condition passes, get the model with the fewest coefficients (and account for ties)
final_mod_name <- final_candidates_df[which(final_candidates_df$Num_Vars == min(final_candidates_df$Num_Vars)), ]$Method
stopifnot(length(final_mod_name) == 1)
print(paste0(final_mod_name, " is chosen for its interpretability."))

# -----------------------------------------------------------------------------
# Make predictions using the chosen model and the test set
# -----------------------------------------------------------------------------
# Rename the chosen model to `final_mod`
final_mod <- models_list[[final_mod_name]]

# Prepare test data
test_final_mod <- x_test_fac
test_final_mod$Churn <- y_test_fac

# Tune the prediction threshold using out-of-fold predictions
out_of_fold <- final_mod$pred
roc_cv <- roc(out_of_fold$obs, out_of_fold$Yes, levels = c("No", "Yes"), direction = "<")
best_threshold <- coords(roc_cv, x = "best", best.method = "youden", ret = "threshold")

# Get predicted probabilities
pred_prob_final_mod <- predict(
  final_mod,
  newdata = test_final_mod,
  type = "prob"
)
# Get predicted classes
pred_class_final_mod <- factor(
  ifelse(pred_prob_final_mod[, "Yes"] > best_threshold$threshold[1], "Yes", "No"),
  levels = levels(test_final_mod$Churn)
)

# Plot the test ROC curve
roc_obj_final_mod <- roc(
  response = test_final_mod$Churn, 
  predictor = pred_prob_final_mod[, "Yes"], 
  levels = c("No", "Yes"), 
  direction = "<"
)
plot(roc_obj_final_mod, main = "Test ROC Curve", print.auc = TRUE)   # Figure 2 in the report

# Create and show the confusion matrix
cm_final_mod <- confusionMatrix(
  data = pred_class_final_mod,
  reference = test_final_mod$Churn,
  positive = "Yes", 
  mode = "everything"
)
cm_final_mod

# For exporting confusion matrix to report
kable(cm_final_mod$table, format = "latex", booktabs = TRUE, caption = "Confusion Matrix") %>%
  add_header_above(c("Predicted" = 1, "Actual" = ncol(cm_final_mod$table)))

# For exporting confusion matrix metrics to report
cm_final_mod_metrics <- c(cm_final_mod$overall[c("Accuracy")], 
                          cm_final_mod$byClass[c("Sensitivity", "Specificity", "Precision")])
cm_final_mod_metrics_df <- data.frame(
  Metric = names(cm_final_mod_metrics),
  Value = round(as.numeric(cm_final_mod_metrics), 4)
)
kable(cm_final_mod_metrics_df, format = "latex", booktabs = TRUE, row.names = FALSE) %>%
  kable_styling(latex_options = "hold_position")

# Get the test AUC
auc_test_final_mod <- as.numeric(auc(roc_obj_final_mod))
auc_test_final_mod

# Display 95% confidence interval for test AUC
auc_ci <- ci.auc(roc_obj_final_mod, method = "delong", conf.level = 0.95)
auc_ci