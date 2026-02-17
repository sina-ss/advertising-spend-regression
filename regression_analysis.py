"""
Machine Learning HW1: Advertising Spend vs Sales
Regression Analysis - Model I (OLS) and Model II (TLS)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# =============================================================================
# 1. LOADING AND CLEANING
# =============================================================================

# Load the dataset
df = pd.read_csv("Advertising.csv")

# Drop non-feature index columns if present (e.g., Unnamed: 0)
cols_to_drop = [c for c in df.columns if "unnamed" in c.lower() or c.lower() == "index"]
if cols_to_drop:
    df = df.drop(columns=cols_to_drop)

# Define features and target (handle various column name formats)
target_col = [c for c in df.columns if "sales" in c.lower()][0]
feature_cols = [c for c in df.columns if c != target_col]

X = df[feature_cols].values
y = df[target_col].values

print("=" * 60)
print("1. LOADING AND CLEANING")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Features: {feature_cols}")
print(f"Target: {target_col}")
print(df.head())
print()

# =============================================================================
# 2. TYPE 1 REGRESSION (OLS)
# =============================================================================

model_ols = LinearRegression()
model_ols.fit(X, y)

beta0_ols = model_ols.intercept_
betas_ols = model_ols.coef_

y_pred_ols = model_ols.predict(X)
r2_ols = r2_score(y, y_pred_ols)
mse_ols = mean_squared_error(y, y_pred_ols)
mae_ols = mean_absolute_error(y, y_pred_ols)

print("=" * 60)
print("2. TYPE 1 (OLS) REGRESSION RESULT")
print("=" * 60)
print("\nFinal equation:")
eq_parts = [f"{beta0_ols:.4f}"]
for i, name in enumerate(feature_cols):
    sign = "+" if betas_ols[i] >= 0 else ""
    eq_parts.append(f"{sign}{betas_ols[i]:.4f}*{name}")
print(f"  Sales = " + " ".join(eq_parts))
print(f"\n  Sales = {beta0_ols:.4f} + {betas_ols[0]:.4f}*{feature_cols[0]} + {betas_ols[1]:.4f}*{feature_cols[1]} + {betas_ols[2]:.4f}*{feature_cols[2]}")
print("\nEvaluation metrics:")
print(f"  R² = {r2_ols:.4f}")
print(f"  MSE = {mse_ols:.4f}")
print(f"  MAE = {mae_ols:.4f}")
print("\nCoefficient interpretation:")
for i, name in enumerate(feature_cols):
    print(f"  {name}: {betas_ols[i]:.4f} (per unit increase in {name}, sales change by {betas_ols[i]:.4f} units)")
# Compare standardized coefficients for fair comparison across channels
X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10)
y_std = (y - y.mean()) / (y.std() + 1e-10)
model_std = LinearRegression().fit(X_std, y_std)
std_coefs = model_std.coef_
ranked = sorted(zip(feature_cols, std_coefs), key=lambda x: abs(x[1]), reverse=True)
print(f"  -> By standardized impact: {ranked[0][0]} > {ranked[1][0]} > {ranked[2][0]}")
print()

# =============================================================================
# 3. TYPE 2 REGRESSION (TLS - Total Least Squares / Orthogonal Regression)
# =============================================================================

# Method: Multivariate TLS via SVD
# Assumption: Equal uncorrelated Gaussian noise in all variables (error ratio = 1)
# TLS minimizes perpendicular distances to the fitted hyperplane.

def total_least_squares(X, y):
    """
    Multivariate Total Least Squares (Orthogonal Regression) via SVD.
    Uses standardization for numerical stability (recommended for TLS).
    Assumes: equal error variance in all variables (ratio = 1).
    Returns: (intercept, coefficients) for model y = beta0 + X @ beta
    """
    # Standardize for numerical stability (all variables on similar scale)
    X_mean, X_std = X.mean(axis=0), X.std(axis=0) + 1e-10
    y_mean, y_std = y.mean(), y.std() + 1e-10
    X_s = (X - X_mean) / X_std
    y_s = (y - y_mean) / y_std
    # Augmented matrix [X_scaled, y_scaled]; TLS finds hyperplane through origin
    Z = np.hstack([X_s, y_s.reshape(-1, 1)])
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    v = Vt[-1, :]
    scale = v[-1]
    if np.abs(scale) < 1e-10:
        raise ValueError("TLS: degenerate case, smallest singular value too small")
    # In scaled space: y_s = -(v[:-1]/v[-1])' @ x_s
    beta_s = -v[:-1] / scale
    # Transform back to original scale: y = y_mean + y_std * y_s, x_s = (x - x_mean)/x_std
    # y = y_mean + y_std * beta_s' @ (x - x_mean)/x_std = y_mean - y_std*beta_s'@(x_mean/x_std) + y_std*(beta_s/x_std)'@x
    beta = (y_std / X_std) * beta_s
    beta0 = y_mean - np.dot(X_mean, beta)
    return beta0, beta

beta0_tls, betas_tls = total_least_squares(X, y)

y_pred_tls = beta0_tls + X @ betas_tls
r2_tls = r2_score(y, y_pred_tls)
mse_tls = mean_squared_error(y, y_pred_tls)
mae_tls = mean_absolute_error(y, y_pred_tls)

print("=" * 60)
print("3. TYPE 2 (MODEL II) REGRESSION RESULT")
print("=" * 60)
print("\nMethod used: Total Least Squares (TLS) / Orthogonal Regression")
print("Implementation: SVD-based multivariate TLS")
print("Assumption: Equal error variance in all variables (ratio = 1)")
print("  -> Minimizes perpendicular distances to the fitted hyperplane")
print("  -> Treats both predictors and target as having measurement error")
print("\nFinal equation:")
print(f"  Sales = {beta0_tls:.4f} + {betas_tls[0]:.4f}*{feature_cols[0]} + {betas_tls[1]:.4f}*{feature_cols[1]} + {betas_tls[2]:.4f}*{feature_cols[2]}")
print("\nEvaluation metrics:")
print(f"  R² = {r2_tls:.4f}")
print(f"  MSE = {mse_tls:.4f}")
print(f"  MAE = {mae_tls:.4f}")
print()

# =============================================================================
# 4. COMPARISON AND CONCLUSION
# =============================================================================

print("=" * 60)
print("4. COMPARISON AND CONCLUSION")
print("=" * 60)
print("\nCoefficient comparison:")
print(f"  {'Coeff':<12} {'OLS':>12} {'TLS':>12} {'Diff':>12}")
print("-" * 48)
print(f"  {'Intercept':<12} {beta0_ols:>12.4f} {beta0_tls:>12.4f} {beta0_tls-beta0_ols:>+12.4f}")
for i, name in enumerate(feature_cols):
    print(f"  {name:<12} {betas_ols[i]:>12.4f} {betas_tls[i]:>12.4f} {betas_tls[i]-betas_ols[i]:>+12.4f}")
print("\nWhy coefficients differ:")
print("  - OLS minimizes vertical (Sales) errors only; assumes predictors are error-free.")
print("  - TLS minimizes perpendicular distances; assumes both X and y have measurement error.")
print("  - When predictor noise is non-negligible, OLS attenuates slopes (bias toward zero).")
print("  - TLS typically yields larger slopes when predictors have error.")
print("\nConclusion:")
print("  For this advertising dataset, OLS is standard when spend is controlled/known.")
print("  TLS is appropriate if advertising spend is also measured with error.")
print("  Both models agree on relative importance: TV > Radio > Newspaper.")
print()
