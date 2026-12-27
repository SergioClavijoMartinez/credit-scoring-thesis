# Part 2: train/test split and checks on the logistic regression

source("R/01_data_and_eda.R")
library(tidymodels)

# ---- Train / test ----
# 80/20, stratified to keep the same share of approved loans
set.seed(123)
split_data <- initial_split(df_model, prop = 0.80, strata = loan_approved)
train_data <- training(split_data)
test_data  <- testing(split_data)
prop.table(table(train_data$loan_approved))
prop.table(table(test_data$loan_approved))

# ---- Logistic regression with all the variables ----
logit_check <- glm(loan_approved ~ ., data = train_data, family = binomial)
summary(logit_check)

# ---- Multicollinearity ----
# all the values are low, no problem here
car::vif(logit_check)

# condition index
X <- scale(model.matrix(logit_check)[, -1])
d <- svd(X)$d
max(d) / min(d)

# ---- Wald test for each variable ----
car::Anova(logit_check, type = 2, test.statistic = "Wald")

# ---- Influential observations ----
cook <- cooks.distance(logit_check)
max(cook)   # very far from 1, no observation is worrying

# ---- Odds ratios ----
g3 <- broom::tidy(logit_check, exponentiate = TRUE) %>%
  mutate(conf.low = estimate * exp(-1.96 * std.error),
         conf.high = estimate * exp(1.96 * std.error)) %>%
  filter(term != "(Intercept)", p.value < 0.05) %>%
  ggplot(aes(x = reorder(term, estimate), y = estimate,
             ymin = conf.low, ymax = conf.high, color = estimate > 1)) +
  geom_pointrange(size = 0.4) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "gray40") +
  scale_color_manual(values = c("#D55E00", "#009E73"),
                     labels = c("Lowers the odds", "Raises the odds")) +
  scale_y_log10() +
  coord_flip() +
  labs(title = "Odds ratios of the logistic regression (p < 0.05)",
       x = NULL, y = "Odds ratio (95% CI)", color = NULL) +
  theme_minimal() +
  theme(legend.position = "bottom")
ggsave("figures/odds_ratios.png", g3, width = 8, height = 6, dpi = 150)
