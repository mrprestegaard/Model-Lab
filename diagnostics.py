"""Descriptive holdout diagnostics and conditional OLS inference."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, average_precision_score, roc_auc_score
from sklearn.calibration import calibration_curve


def residual_summary(y, predicted):
    residual = np.asarray(y, float) - np.asarray(predicted, float)
    # Shapiro-Wilk's p-value is not recommended for n > 5000; use a reproducible subsample.
    sample = residual
    if len(sample) > 5000:
        sample = np.random.default_rng(42).choice(sample, 5000, replace=False)
    w, p = (np.nan, np.nan)
    if len(sample) >= 3 and np.ptp(sample) > 0:
        w, p = stats.shapiro(sample)
    return {"residuals": residual, "Shapiro W": w, "Shapiro p": p, "Shapiro n": len(sample)}


def class_probability_summary(y, probability, class_index):
    binary = (np.asarray(y) == class_index).astype(int)
    probability = np.asarray(probability, float)
    if len(np.unique(binary)) != 2:
        raise ValueError("Both selected-class outcomes are needed for this diagnostic.")
    observed, forecast = calibration_curve(binary, probability, n_bins=10, strategy="quantile")
    return {
        "binary": binary,
        "Brier score": brier_score_loss(binary, probability),
        "ROC-AUC": roc_auc_score(binary, probability),
        "Average precision": average_precision_score(binary, probability),
        "base_rate": binary.mean(), "observed": observed, "forecast": forecast,
    }


def ols_inference(model, X, y):
    """Classical OLS inference on the training design, conditional on preprocessing.

    Refuse rank-deficient designs and designs without residual degrees of freedom.
    Do not silently report invalid p-values or attempt a huge dense conversion.
    """
    prep = model.named_steps["prep"]
    if model.named_steps["model"].__class__.__name__ != "LinearRegression":
        raise ValueError("Classical OLS inference is only supported for Ordinary Least Squares.")
    n, d = len(X), len(prep.get_feature_names_out())
    if d > 150 or n * (d + 1) > 3_000_000:
        raise ValueError("OLS inference limited to 150 encoded features and 3 million design cells.")
    transformed = prep.transform(model.named_steps["features"].transform(X) if "features" in model.named_steps else X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    design = np.column_stack([np.ones(n), np.asarray(transformed, float)])
    names = ["Intercept", *prep.get_feature_names_out().tolist()]
    k = design.shape[1]
    if n <= k:
        raise ValueError("OLS inference requires more observations than fitted coefficients.")
    u, s, vt = np.linalg.svd(design, full_matrices=False)
    tol = s[0] * max(design.shape) * np.finfo(float).eps
    if (s <= tol).any():
        raise ValueError("The OLS design is rank deficient. Remove redundant or constant features.")
    fitted = model.named_steps["model"]
    beta = np.r_[float(fitted.intercept_), np.asarray(fitted.coef_).ravel()]
    residual = np.asarray(y, float) - model.predict(X)
    df_resid = n - k
    rss = float(residual @ residual)
    if rss <= np.finfo(float).eps * max(1, float(np.asarray(y) @ np.asarray(y))):
        raise ValueError("Near-perfect fit: residual variance is too small for reliable classical inference.")
    sigma2 = rss / df_resid
    inv_xtx = (vt.T / s**2) @ vt
    se = np.sqrt(sigma2 * inv_xtx.diagonal())
    t = beta / se
    critical = stats.t.ppf(.975, df_resid)
    table = pd.DataFrame({
        "Term": names, "Coefficient": beta, "Std. error": se, "t statistic": t,
        "p-value": 2 * stats.t.sf(np.abs(t), df_resid),
        "95% CI low": beta - critical * se, "95% CI high": beta + critical * se,
    })
    # VIF is the diagonal of the inverse centered cross-product times centered sum of squares.
    centered = design[:, 1:] - design[:, 1:].mean(axis=0)
    vif = pd.DataFrame({"Term": names[1:], "VIF": inv_xtx.diagonal()[1:] * (centered**2).sum(axis=0)})
    leverage = np.sum(u**2, axis=1)
    cook = np.full(n, np.nan)
    valid = leverage < 1 - 1e-10
    cook[valid] = residual[valid]**2 / (k*sigma2) * leverage[valid] / (1-leverage[valid])**2
    # Koenker's studentized Breusch-Pagan LM test using squared OLS residuals.
    squared = residual**2
    tss = ((squared-squared.mean())**2).sum()
    bp_lm = bp_p = np.nan
    if tss > np.finfo(float).eps:
        aux_pred = u @ (u.T @ squared)
        aux_r2 = np.clip(1 - ((squared-aux_pred)**2).sum()/tss, 0, 1)
        bp_lm = n * aux_r2
        bp_p = stats.chi2.sf(bp_lm, k-1)
    return {"coefficients": table, "vif": vif, "cook": cook, "leverage": leverage,
            "bp_lm": bp_lm, "bp_p": bp_p, "df_resid": df_resid, "n": n}
