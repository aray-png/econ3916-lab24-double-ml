# The Effect of 401(k) Eligibility on Savings, with Double Machine Learning

**ECON 3916: Applied Machine Learning for Economists — Lab 24**

## Objective

I estimated how much being eligible for a 401(k) plan raises a household's net financial assets, using Double Machine Learning to adjust for income, education and other household traits.

## Data

- 9,915 households from the 1991 Survey of Income and Program Participation (Chernozhukov & Hansen), loaded with `doubleml.datasets.fetch_401K`
- Outcome: `net_tfa`, net total financial assets in dollars
- Treatment: `e401`, 1 if the employer offers a 401(k) plan
- Controls (9): `age`, `inc`, `fsize`, `educ`, `db`, `marr`, `twoearn`, `pira`, `hown`
- 3,682 households (37.1%) are eligible and 6,233 (62.9%) are not. Eligible households hold $19,559 more in net financial assets, but they also earn $15,368 more a year and have 0.88 more years of education, so the raw gap overstates the effect of eligibility.

## Methodology

- **Regularization bias on simulated data.** I simulated 1,000 people with 250 covariates, 60 of them confounders, and a true treatment effect of 5.0. I ran LASSO on Y ~ D + X and read off the coefficient on D, then ran Double ML with the same LASSO as both nuisance models.
- **Setting up the estimator.** I named the outcome, the treatment and the controls in a `DoubleMLData` object. I left out three bad controls: `nifa` and `tw`, which are or contain the outcome, and `p401`, which is decided after and because of eligibility.
- **Partially Linear Regression.** I fit a `DoubleMLPLR` model with two random forests (200 trees, max depth 5) as the nuisance models, one predicting wealth and one predicting eligibility, with 5-fold cross-fitting.
- **Rebuilding the estimate by hand.** I took DoubleML's cross-fitted predictions, computed the outcome and treatment residuals, and applied the partialling-out formula θ = Σ d̃ỹ / Σ d̃² (the Frisch-Waugh-Lovell step from Lab 13).
- **Bad controls.** I refit the same model with every column except the outcome and the treatment as controls, which put `nifa`, `tw` and `p401` back in.
- **Heterogeneity.** I split households into income quartiles and fit the model within each one to get a Conditional Average Treatment Effect (CATE) per quartile.
- **My own estimator.** I wrote `dml_by_hand()`, a function that does the cross-fitting itself: for each fold it fits a model to the outcome and to the treatment on the training rows, stores the residuals of the test rows, and then applies the formula once to all rows.

## Key Findings

**1. LASSO on Y ~ D + X is biased; Double ML with the same LASSO is not.**

| Method | Estimate | Bias |
|---|---|---|
| True effect | 5.00 | — |
| Naive LASSO | 6.12 | +1.12 (+22.4%) |
| Double ML (same LASSO) | 4.99 (se 0.24) | −0.01 (−0.2%) |

The LASSO penalty under-fit the confounders, and the confounding they should have absorbed leaked into the coefficient on D, pushing it up. The naive estimate was 4.6 Double ML standard errors from the truth. Seed 42 is a good draw: across 200 seeds of the same design, Double ML averages 5.23 and naive LASSO 6.08, so the LASSO bias is systematic but Double ML is not exactly centred on 5.0 at this sample size.

**2. 401(k) eligibility raises net financial assets by about $8,633.**

| | Value |
|---|---|
| ATE | $8,633 |
| Standard error | $1,304 |
| 95% confidence interval | [$6,077, $11,189] |
| t-statistic | 6.62 |

The interval excludes zero, and the estimate is well below the raw $19,559 gap, because part of that gap is income and education. Rebuilding the estimate from the residuals by hand gave $8,633.21, the same as DoubleML to the cent.

**3. Bad controls wipe out the effect.**

With `nifa`, `tw` and `p401` among the controls, the estimate fell to **−$835** (se $483, 95% CI [−$1,782, $111], p = 0.0836). Same data, same forests, same folds; those three columns are the whole difference. The standard error is smaller, but only because `tw` and `nifa` contain or move with the outcome and explain most of it. I think `tw` does the most damage: total wealth includes net financial assets, so holding it fixed leaves eligibility no room to raise them.

**4. The effect is largest for the highest-income households.**

| Income quartile | CATE | 95% CI |
|---|---|---|
| Q1 | $4,213 | [$2,084, $6,342] |
| Q2 | $3,421 | [$969, $5,873] |
| Q3 | $6,991 | [$3,400, $10,582] |
| Q4 | $19,084 | [$11,178, $26,989] |

Q4's interval does not overlap any of the others, while Q1, Q2 and Q3 overlap each other, so the clear finding is that the top quartile's effect is larger than the rest. One explanation is that higher-income households have spare income to put into a 401(k) and existing savings they can move into it.

**5. My own cross-fitted estimator matches DoubleML.**

`dml_by_hand()` reproduced the estimate on Step 2's folds: **$8,633.21**, equal to DoubleML's $8,633.21. It also passed the check on a second, shuffled and renamed table with a linear regression and 4 folds.

## Tools

Python, `doubleml` 0.11.4, scikit-learn 1.8+, pandas, NumPy, Matplotlib, Google Colab.
