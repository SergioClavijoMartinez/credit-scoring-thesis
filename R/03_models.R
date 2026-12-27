# Part 3: fit and compare the five models
# Careful: it takes a long time, mostly because of the SVM

source("R/02_logistic_diagnostics.R")
library(xgboost)
library(vip)

# ---- Cross-validation and preprocessing ----
set.seed(123)
folds <- vfold_cv(train_data, v = 5, strata = loan_approved)

# the recipe is computed again inside each fold so nothing leaks
rec <- recipe(loan_approved ~ ., data = train_data) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_other(all_nominal_predictors(), threshold = 0.02) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE) %>%
  step_zv(all_predictors()) %>%
  step_corr(all_numeric_predictors(), threshold = 0.90) %>%
  step_normalize(all_numeric_predictors())

# the reference class is "No" (the first one), so sens and spec refer to it
my_metrics <- metric_set(roc_auc, pr_auc, accuracy, sens, spec, precision, f_meas)

# ---- The five models ----
m_logit <- logistic_reg() %>% set_engine("glm")

m_tree <- decision_tree(mode = "classification", tree_depth = tune(),
                        min_n = tune(), cost_complexity = tune()) %>%
  set_engine("rpart")

m_rf <- rand_forest(mode = "classification", mtry = tune(), min_n = tune(), trees = 500) %>%
  set_engine("ranger", importance = "impurity")

m_xgb <- boost_tree(mode = "classification", trees = 500, tree_depth = tune(),
                    learn_rate = tune(), loss_reduction = tune(), min_n = tune(),
                    sample_size = tune(), mtry = tune()) %>%
  set_engine("xgboost")

m_svm <- svm_rbf(mode = "classification", cost = tune(), rbf_sigma = tune()) %>%
  set_engine("kernlab")

# ---- Values to try ----
grid_tree <- grid_regular(tree_depth(c(2L, 10L)), min_n(c(5L, 30L)),
                          cost_complexity(c(-4, -1)), levels = 4)
grid_rf <- grid_regular(mtry(c(2L, 15L)), min_n(c(2L, 20L)), levels = 4)

set.seed(123)
grid_xgb <- grid_space_filling(tree_depth(), learn_rate(), loss_reduction(), min_n(),
                               sample_prop(), finalize(mtry(), select(train_data, -loan_approved)),
                               size = 20, type = "latin_hypercube")
grid_svm <- grid_regular(cost(), rbf_sigma(), levels = 5)

# ---- Tuning ----
# for each model: find the best combination by ROC-AUC and close the workflow
tune_model <- function(model, grid) {
  wf <- workflow() %>% add_recipe(rec) %>% add_model(model)
  set.seed(123)
  res <- tune_grid(wf, resamples = folds, grid = grid, metrics = metric_set(roc_auc))
  print(select_best(res, metric = "roc_auc"))
  finalize_workflow(wf, select_best(res, metric = "roc_auc"))
}

final_models <- list(
  `Logistic regression` = workflow() %>% add_recipe(rec) %>% add_model(m_logit),
  `Decision tree`       = tune_model(m_tree, grid_tree),
  `Random forest`       = tune_model(m_rf, grid_rf),
  XGBoost               = tune_model(m_xgb, grid_xgb),
  SVM                   = tune_model(m_svm, grid_svm)
)

# ---- Results on the test set ----
set.seed(123)
on_test <- map(final_models, ~ last_fit(.x, split = split_data, metrics = my_metrics))

results <- imap_dfr(on_test, ~ mutate(collect_metrics(.x), model = .y)) %>%
  select(model, .metric, .estimate) %>%
  pivot_wider(names_from = .metric, values_from = .estimate) %>%
  mutate(across(where(is.numeric), ~ round(.x, 3)))
print(results, width = Inf)

# ---- XGBoost confusion matrix ----
pred_xgb <- collect_predictions(on_test$XGBoost)
conf_mat(pred_xgb, truth = loan_approved, estimate = .pred_class)

# ---- ROC curves ----
g4 <- imap_dfr(on_test, ~ collect_predictions(.x) %>%
                 roc_curve(truth = loan_approved, .pred_No) %>%
                 mutate(model = .y)) %>%
  ggplot(aes(x = 1 - specificity, y = sensitivity, color = model)) +
  geom_path(linewidth = 0.8) +
  geom_abline(linetype = "dashed", color = "gray60") +
  coord_equal() +
  labs(title = "ROC curves on the test set", x = "1 - specificity", y = "Sensitivity", color = NULL) +
  theme_minimal()
ggsave("figures/roc_curves.png", g4, width = 7, height = 6, dpi = 150)

# ---- Most important variables ----
g5 <- extract_fit_parsnip(on_test$XGBoost) %>%
  vip(num_features = 15, aesthetics = list(fill = "#2166AC")) +
  labs(title = "Most important variables in XGBoost (gain)", y = "Importance") +
  theme_minimal()
ggsave("figures/xgboost_importance.png", g5, width = 7, height = 5, dpi = 150)
