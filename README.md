# Effect of Ridge and Lasso Regularization on Linear Regression Performance

**Student:** Syed Muhammad Taqi (Roll No. 26-I-8022, Section: MSDS(A))  
**Institution:** National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad  
**Course:** Mathematical and Statistical Foundations for Data Science & Computational Intelligence  
**Track:** Standard Track 2 — Regression & Regularization (Ridge & Lasso)

## Research Question
On the UCI White Wine Quality dataset (`CC BY 4.0`), how does varying the regularization strength $\alpha$ across a logarithmic grid ($10^{-3}$ to $10^{3}$) change validation/held-out RMSE and the number of non-zero coefficients for Ridge and Lasso regression compared to an Ordinary Least Squares (OLS) baseline across multiple train/validation/test split seeds?

## Dataset
- **Name:** White Wine Quality Dataset (UCI Machine Learning Repository)
- **Licence:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
- **Size:** 4,898 instances, 11 physicochemical input features, 1 target (`quality`), 0 missing values
- **Citation:** Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). *Wine Quality*. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T

## Methodology
1. **Data Split:** 70% Train (3,428), 15% Validation (735), and 15% Held-Out Test (735).
2. **Leakage-Free Preprocessing:** `StandardScaler` is fit exclusively on the training set and applied to validation and test splits.
3. **Hyperparameter Sweep:** Ridge ($L_2$) and Lasso ($L_1$) are evaluated across 25 log-spaced values of $\alpha \in [10^{-3}, 10^{3}]$, selecting the optimal $\alpha$ strictly via validation RMSE.
4. **Stability Check:** Experiments are repeated across 5 split seeds (`1, 7, 21, 42, 99`).

## Key Results (Seed 42 Held-Out Test Set)
| Model | Selected $\alpha$ | Test RMSE | Test MAE | Test $R^2$ | Non-Zero Coefs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OLS (Baseline) | — | 0.774370 | 0.601782 | 0.267076 | 11 / 11 |
| Ridge ($L_2$) | 0.001 | 0.774370 | 0.601782 | 0.267076 | 11 / 11 |
| Lasso ($L_1$) | 0.001 | 0.774792 | 0.602523 | 0.266276 | 11 / 11 |

## Repository Structure
- `ridge_lasso_wine_quality.ipynb` — Runnable Python notebook containing preprocessing, $\alpha$ sweeps, plots, and multi-seed evaluation
- `validation_rmse_vs_alpha.png` — Validation RMSE curve across $\alpha \in [10^{-3}, 10^{3}]$
- `coefficient_paths.png` — Ridge and Lasso coefficient regularization paths
- `MSF_Final_Project_Paper_Taqi.pdf` — Workshop-style final project report