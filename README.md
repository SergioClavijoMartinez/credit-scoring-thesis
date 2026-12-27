# Predicting loan approval

Bachelor's thesis in Applied Statistics (Complutense University of Madrid, June 2026). With data from 20,000 applications, can we predict if a loan will be approved or rejected? And do we need a complex model to do it?

## Results

Five models compared on 4,000 applications they had never seen (figures from the thesis):

| Model | ROC-AUC | Accuracy |
|---|---|---|
| **XGBoost** | **0.974** | 0.921 |
| Logistic regression | 0.973 | 0.924 |
| SVM (radial kernel) | 0.973 | 0.925 |
| Random forest | 0.962 | 0.910 |
| Decision tree | 0.936 | 0.878 |

**The conclusion:** logistic regression, which can be explained variable by variable, performs practically the same as XGBoost.

![ROC curves](figures/roc_curves.png)

## The decisions that matter

1. **Leaving `RiskScore` out.** It separates approved and rejected loans almost perfectly because it sums up the decision itself. Using it would give even better metrics, but it would be data leakage.
2. **Removing what is only known after deciding**, such as the interest rate or the monthly payment, and the repeated variables (yearly and monthly income, for example).
3. **Same rules for every model:** 80% train and 20% test, 5-fold cross-validation, and the preprocessing computed again inside each fold.
4. **Looking beyond accuracy.** Only 24% of the applications are approved. XGBoost finds 80% of the approved ones and is right in 86% of the ones it marks as approved.

**What weighs the most:** income and loan amount in XGBoost. In the logistic regression, previous defaults and education level also stand out.

## Limitations

- The data comes from Kaggle, not from a bank, and it is too clean: it looks synthetic. With real data the performance would be lower.
- The models predict the approval decision, **not** whether the customer will pay the loan back.

## Structure

```
├── R/
│   ├── 01_data_and_eda.R             loading, cleaning and first plots
│   ├── 02_logistic_diagnostics.R     collinearity, Wald, influence and odds ratios
│   └── 03_models.R                   fits and compares the five models
├── data/                             the csv goes here
└── figures/
```

## How to run it

1. Download [Financial Risk for Loan Approval](https://www.kaggle.com/datasets/lorenzozoppelletto/financial-risk-for-loan-approval) from Kaggle and save the csv as `data/Loan.csv`.
2. Install the packages:

```r
install.packages(c("tidyverse", "tidymodels", "janitor", "corrplot", "car",
                   "xgboost", "ranger", "rpart", "kernlab", "vip"))
```

3. Run `R/03_models.R` from the main folder (it calls the other two). It takes hours, almost all of it because of the SVM. Scripts 01 and 02 take seconds.

The metrics can change slightly depending on the package versions.
