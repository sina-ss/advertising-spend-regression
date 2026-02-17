# Machine Learning HW1: Advertising Spend vs Sales

## Regression Analysis Report

**Task:** Analyze the impact of advertising spend on sales across multiple channels using Type 1 (OLS) and Type 2 (TLS) regression.

---

## 1. Loading and Cleaning

```
============================================================
1. LOADING AND CLEANING
============================================================
Shape: (200, 4)
Columns: ['TV', 'radio', 'newspaper', 'sales']
Features: ['TV', 'radio', 'newspaper']
Target: sales
      TV  radio  newspaper  sales
0  230.1   37.8       69.2   22.1
1   44.5   39.3       45.1   10.4
2   17.2   45.9       69.3    9.3
3  151.5   41.3       58.5   18.5
4  180.8   10.8       58.4   12.9
```

- **Dataset:** `Advertising.csv` (Kaggle: Advertising Spend vs Sales)
- **Shape:** 200 rows × 4 columns
- **Columns:** `TV`, `radio`, `newspaper` (features), `sales` (target)
- **Index columns:** None present; no `Unnamed: 0` to drop
- **Preprocessing:** Features standardized for Model II (TLS) to ensure numerical stability and equal scaling (required for the equal error-variance assumption)

---

## 2. Type 1 (OLS) Regression Result

```
============================================================
2. TYPE 1 (OLS) REGRESSION RESULT
============================================================

Final equation:
  Sales = 2.9389 +0.0458*TV +0.1885*radio -0.0010*newspaper

  Sales = 2.9389 + 0.0458*TV + 0.1885*radio + -0.0010*newspaper

Evaluation metrics:
  R² = 0.8972
  MSE = 2.7841
  MAE = 1.2520

Coefficient interpretation:
  TV: 0.0458 (per unit increase in TV, sales change by 0.0458 units)
  radio: 0.1885 (per unit increase in radio, sales change by 0.1885 units)
  newspaper: -0.0010 (per unit increase in newspaper, sales change by -0.0010 units)
  -> By standardized impact: TV > radio > newspaper
```

**Method:** Ordinary Least Squares (multiple linear regression)  
**Model:** \(\widehat{Sales} = \beta_0 + \beta_1 \cdot TV + \beta_2 \cdot radio + \beta_3 \cdot newspaper\)

**Final equation:** Sales = 2.9389 + 0.0458·TV + 0.1885·radio − 0.0010·newspaper

| Metric | Value  |
| ------ | ------ |
| R²     | 0.8972 |
| MSE    | 2.7841 |
| MAE    | 1.2520 |

---

## 3. Type 2 (Model II) Regression Result

```
============================================================
3. TYPE 2 (MODEL II) REGRESSION RESULT
============================================================

Method used: Total Least Squares (TLS) / Orthogonal Regression
Implementation: SVD-based multivariate TLS
Assumption: Equal error variance in all variables (ratio = 1)
  -> Minimizes perpendicular distances to the fitted hyperplane
  -> Treats both predictors and target as having measurement error

Final equation:
  Sales = 2.3999 + 0.0483*TV + 0.2005*radio + -0.0047*newspaper

Evaluation metrics:
  R² = 0.8944
  MSE = 2.8616
  MAE = 1.2619
```

**Method:** Total Least Squares (TLS) / Orthogonal Regression  
**Implementation:** SVD-based multivariate TLS  
**Assumption:** Equal error variance in all variables (ratio = 1)

**Final equation:** Sales = 2.3999 + 0.0483·TV + 0.2005·radio − 0.0047·newspaper

| Metric | Value  |
| ------ | ------ |
| R²     | 0.8944 |
| MSE    | 2.8616 |
| MAE    | 1.2619 |

---

## 4. Comparison and Conclusion

```
============================================================
4. COMPARISON AND CONCLUSION
============================================================

Coefficient comparison:
  Coeff                 OLS          TLS         Diff
------------------------------------------------
  Intercept          2.9389       2.3999      -0.5390
  TV                 0.0458       0.0483      +0.0025
  radio              0.1885       0.2005      +0.0119
  newspaper         -0.0010      -0.0047      -0.0037

Why coefficients differ:
  - OLS minimizes vertical (Sales) errors only; assumes predictors are error-free.
  - TLS minimizes perpendicular distances; assumes both X and y have measurement error.
  - When predictor noise is non-negligible, OLS attenuates slopes (bias toward zero).
  - TLS typically yields larger slopes when predictors have error.

Conclusion:
  For this advertising dataset, OLS is standard when spend is controlled/known.
  TLS is appropriate if advertising spend is also measured with error.
  Both models agree on relative importance: TV > Radio > Newspaper.
```

| Coefficient | OLS     | TLS     | Diff    |
| ----------- | ------- | ------- | ------- |
| Intercept   | 2.9389  | 2.3999  | −0.5390 |
| TV          | 0.0458  | 0.0483  | +0.0025 |
| radio       | 0.1885  | 0.2005  | +0.0119 |
| newspaper   | −0.0010 | −0.0047 | −0.0037 |

---

## 5. Code

See `regression_analysis.py` for the full Python implementation. Run with:

```bash
python regression_analysis.py
```

(Ensure `Advertising.csv` is in the working directory.)
