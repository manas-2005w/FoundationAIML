# Site Engineer Brief

## Purpose

This brief translates the machine learning study of concrete compressive strength
into operational guidance for site engineers and project planners.

The target quantity is **compressive strength in megapascals (MPa)**, estimated
from mix composition and curing age. The dataset is the official UCI Concrete
Compressive Strength collection (Yeh, 1998): 1,030 laboratory observations with
eight quantitative inputs.

## What the models actually estimate

Predictions are statistical interpolations of historical laboratory results.
They are **not** a 28-day cylinder test, **not** a certified strength value, and
**not** evidence of compliance with IS 456, ACI 318, Eurocode 2, or any other
structural standard.

The best-performing model on the held-out test split (20% of the cleaned data,
`random_state=42`) is **XGBoost**.

Held-out test metrics for that model:

- RMSE: 4.389 MPa
- MAE: 2.905 MPa
- R²: 0.935

## Error profile (held-out test set, XGBoost)

Absolute prediction error percentiles:

- 50th percentile (median): 1.91 MPa
- 75th percentile: 3.71 MPa
- 90th percentile: 6.32 MPa
- 95th percentile: 8.91 MPa
- 99th percentile: 15.49 MPa
- Maximum absolute error: 25.35 MPa

Direction of error:

- Overprediction rate (predicted > actual): 45.3%
- Underprediction rate (predicted < actual): 54.7%

Mean residual (predicted − actual): -0.564 MPa.

### Errors by curing-age group

| Age group | N | Mean abs error (MPa) | Median | Max |
|---|---:|---:|---:|---:|
| Early Curing | 56 | 2.72 | 1.72 | 11.79 |
| Extended Curing | 27 | 2.31 | 1.93 | 6.96 |
| Long-Term Curing | 29 | 1.73 | 0.99 | 6.30 |
| Standard Curing | 89 | 3.58 | 2.59 | 25.35 |

## Why overprediction is dangerous

If the model **overpredicts** strength, a mix may be treated as adequate when the
hardened concrete is weaker than estimated. That can affect formwork stripping
schedules, early loading, and—if misused as a substitute for testing—structural
acceptance. Overprediction is therefore the more hazardous error direction for
safety-critical decisions.

Underprediction is conservative for strength but can still cause waste, delay,
and unnecessary mix redesign. Neither direction is a substitute for laboratory
testing when acceptance is required.

## Why a low RMSE does not establish structural safety

RMSE is an **average** of squared errors on a historical test split. It does not:

- bound the error of the next mix placed on site;
- cover mixes outside the training ranges (unusual binders, extreme ages, or
  field-cured conditions);
- include workmanship, compaction, temperature, humidity, or testing procedure;
- satisfy the sampling and testing rules of a construction specification.

A model can have a respectable R² and still produce individual errors of several
megapascals—large enough to matter near a specified characteristic strength.

## Feature-engineering note (Linear Regression study)

Experiment A used the original eight features. Experiment B added water–cement
ratio and curing-age groups.

- Experiment A RMSE: 11.192 MPa
- Experiment B RMSE: 7.576 MPa

Engineered features did reduce Linear
Regression test RMSE. The production comparison of non-linear models was kept on
the original eight features so rankings remain comparable.

## WHEN TO TRUST

Use the application for **preliminary estimation and planning** when:

- the mix proportions and age lie within the ranges observed in the training data;
- the result is treated as an **order-of-magnitude planning aid**, not a test result;
- a qualified engineer reviews the estimate alongside mix design practice;
- decisions are limited to scheduling, comparative mix screening, or classroom /
  research demonstration.

## WHEN TO WAIT

Wait for laboratory testing (and do not use the estimate as acceptance) when:

- structural acceptance, load-bearing decisions, or safety-critical work is involved;
- the mix is unusual (new admixtures, recycled aggregates, field-cured extremes);
- inputs fall outside the training distribution;
- contractual or code-required cylinder/cube tests are specified;
- early-age formwork removal or prestressing depends on measured strength.

## Model comparison snapshot (held-out test set)

     rmse      mae       r2               model                       display_name
 4.389347 2.905134 0.935419             xgboost                            XGBoost
 5.109620 3.474308 0.912485       random_forest                      Random Forest
 5.944241 4.500774 0.881560 polynomial_degree_3   Polynomial Regression (degree 3)
 6.147096 4.382747 0.873338      neural_network                     Neural Network
 8.308817 6.220534 0.768589 polynomial_degree_2   Polynomial Regression (degree 2)
11.192176 8.896017 0.580111    gradient_descent Gradient Descent Linear Regression
11.192200 8.896028 0.580109   linear_regression     Scikit-learn Linear Regression

## Bottom line

Machine learning can shorten **planning** cycles by providing an early numerical
estimate. It cannot shorten the **acceptance** cycle. Until a laboratory result
is in hand, treat every prediction as an uncertified estimate.

*Not a laboratory-tested strength value. Not a structural approval.*
