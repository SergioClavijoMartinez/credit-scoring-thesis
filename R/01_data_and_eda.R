# Bachelor's thesis - Predicting loan approval
# Part 1: load the data, clean it and take a first look

library(tidyverse)
library(janitor)
library(corrplot)

set.seed(123)
dir.create("figures", showWarnings = FALSE)

# ---- Load ----
# the csv comes from Kaggle (link in the README) and goes in the data folder
df <- read_csv("data/Loan.csv", show_col_types = FALSE) %>%
  clean_names()

# ---- Variable types ----
df <- df %>%
  mutate(
    application_date = ymd(application_date),
    loan_approved = factor(loan_approved, levels = c(0, 1), labels = c("No", "Yes")),
    across(c(employment_status, education_level, marital_status,
             home_ownership_status, loan_purpose), as.factor),
    across(c(bankruptcy_history, previous_loan_defaults),
           ~ factor(.x, levels = c(0, 1), labels = c("No", "Yes")))
  )

dim(df)
sum(is.na(df))   # no missing values

# ---- Target ----
# 76% of the loans are rejected and 24% approved
df %>%
  count(loan_approved) %>%
  mutate(share = n / sum(n))

g1 <- ggplot(df, aes(x = loan_approved, fill = loan_approved)) +
  geom_bar(show.legend = FALSE) +
  labs(title = "Approved and rejected applications", x = "Approved", y = "Applications") +
  theme_minimal()
ggsave("figures/target.png", g1, width = 6, height = 4, dpi = 150)

# ---- RiskScore ----
# it splits the two classes almost perfectly, so I suspect data leakage
df %>%
  group_by(loan_approved) %>%
  summarise(mean = mean(risk_score), median = median(risk_score), sd = sd(risk_score))

g2 <- ggplot(df, aes(x = loan_approved, y = risk_score, fill = loan_approved)) +
  geom_boxplot(alpha = 0.7, show.legend = FALSE) +
  labs(title = "RiskScore by loan decision", x = "Approved", y = "RiskScore") +
  theme_minimal()
ggsave("figures/risk_score.png", g2, width = 6, height = 4, dpi = 150)

cor.test(df$risk_score, as.numeric(df$loan_approved == "Yes"))

# ---- Correlations ----
cor_matrix <- cor(select(df, where(is.numeric)))
png("figures/correlations.png", width = 1100, height = 1000, res = 130)
corrplot(cor_matrix, method = "color", type = "upper", tl.cex = 0.6, tl.col = "black")
dev.off()

# most correlated pairs, without repeating them
as.data.frame(as.table(cor_matrix)) %>%
  rename(var1 = Var1, var2 = Var2, correlation = Freq) %>%
  filter(as.character(var1) < as.character(var2)) %>%
  arrange(desc(abs(correlation))) %>%
  head(10)

# ---- Variables left out ----
drop_vars <- c(
  "risk_score",                                   # data leakage
  "base_interest_rate", "interest_rate",          # set during or after the decision
  "monthly_loan_payment", "total_debt_to_income_ratio",
  "monthly_income", "age", "total_assets",        # repeated (correlation > 0.97 with another one)
  "application_date"                              # only descriptive
)

df_model <- select(df, -all_of(drop_vars))
