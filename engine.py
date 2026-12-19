"""Train comparable supervised models with leakage-safe preprocessing."""
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
    log_loss, mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def demo(task):
    return (load_breast_cancer(as_frame=True) if task == "Classification"
            else load_diabetes(as_frame=True)).frame


def clean_inputs(X, features=None):
    """Make the model schema consistent during training and inference."""
    X = X[features].copy() if features is not None else X.copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    return X


def make_models(task, seed):
    if task == "Classification":
        return {
            "Dummy (prior)": DummyClassifier(strategy="prior"),
            "Logistic Regression": LogisticRegression(max_iter=4000),
            "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=seed),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=seed),
        }
    return {
        "Dummy (mean)": DummyRegressor(strategy="mean"),
        "Ordinary Least Squares": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1, solver="lsqr"),
        "Lasso Regression": Lasso(alpha=1, max_iter=10000),
        "Elastic Net": ElasticNet(alpha=1, l1_ratio=.5, max_iter=10000),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=seed),
    }


def scores(model, X, y, task, n_classes=None):
    p = model.predict(X)
    if task == "Classification":
        return {
            "Accuracy": accuracy_score(y, p),
            "Balanced accuracy": balanced_accuracy_score(y, p),
            "Precision (weighted)": precision_score(y, p, average="weighted", zero_division=0),
            "Recall (weighted)": recall_score(y, p, average="weighted", zero_division=0),
            "F1 (weighted)": f1_score(y, p, average="weighted", zero_division=0),
            "Log loss": log_loss(y, model.predict_proba(X), labels=np.arange(n_classes)),
        }
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": mean_squared_error(y, p)**.5,
        "R²": r2_score(y, p),
        "Mean error (actual − predicted)": float(np.mean(np.asarray(y) - p)),
    }


def train(df, target, features, task, test_size=.25, seed=42, folds=3, *, return_details=False):
    """CV uses ONLY the training partition; holdout is shared by all models.

    Backward-compatible return: metrics, fitted, X_holdout, y_holdout, encoder.
    Use return_details=True to receive a sixth item with train/CV context.
    """
    if target in features or not features or len(set(features)) != len(features):
        raise ValueError("Select distinct input features and exclude the target.")
    data = df[features + [target]].dropna(subset=[target]).copy()
    X = clean_inputs(data[features])
    if len(data) < 12:
        raise ValueError("At least 12 labeled rows are needed. More are recommended.")
    if X.isna().all().any():
        raise ValueError("Remove features with no usable observed values.")
    y = data[target]
    encoder = None
    if task == "Classification":
        encoder = LabelEncoder()
        y = encoder.fit_transform(y.astype(str))
        n_classes = len(encoder.classes_)
        if n_classes < 2 or np.bincount(y).min() < 2:
            raise ValueError("Classification needs at least two classes and two rows per class.")
    else:
        n_classes = None
        y = pd.to_numeric(y, errors="raise").to_numpy()
        if not np.isfinite(y).all() or np.unique(y).size < 2:
            raise ValueError("Regression requires a finite, nonconstant numeric target.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed,
        stratify=y if encoder is not None else None,
    )
    if task == "Classification" and (
        len(np.unique(y_train)) != n_classes or len(np.unique(y_test)) != n_classes
    ):
        raise ValueError("Each class must occur in both partitions. Try more data or a different holdout fraction.")
    if task == "Regression" and (np.unique(y_train).size < 2 or np.unique(y_test).size < 2):
        raise ValueError("Regression requires variation in both partitions; try more data or another split.")
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in features if c not in numeric]
    # Drop one reference category for OLS estimability; same preprocessing for all models.
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), numeric),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", drop="first")),
        ]), categorical),
    ])
    actual_folds = min(int(folds), len(X_train))
    if encoder is not None:
        actual_folds = min(actual_folds, int(np.bincount(y_train, minlength=n_classes).min()))
    else:
        actual_folds = min(actual_folds, len(X_train)//2)
    cv = None
    if actual_folds >= 2:
        cv = (StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=seed)
              if encoder is not None else KFold(n_splits=actual_folds, shuffle=True, random_state=seed))
    primary = "F1 (weighted)" if encoder is not None else "R²"
    scoring = "f1_weighted" if encoder is not None else "r2"
    rows, fitted, fold_scores, errors = [], {}, {}, {}
    for name, estimator in make_models(task, seed).items():
        model = Pipeline([("prep", clone(prep)), ("model", estimator)])
        try:
            start = perf_counter()
            model.fit(X_train, y_train)
            duration = perf_counter() - start
            train_metrics = scores(model, X_train, y_train, task, n_classes)
            test_metrics = scores(model, X_test, y_test, task, n_classes)
        except Exception as exc:
            errors[name] = f"Training/evaluation failed: {type(exc).__name__}"
            continue
        vals = np.array([])
        if cv is not None:
            try:
                vals = cross_val_score(model, X_train, y_train, cv=cv, scoring=scoring,
                                       n_jobs=1, error_score="raise")
                if not np.isfinite(vals).all():
                    vals = np.array([])
                    errors[name] = "CV produced an undefined score."
            except Exception as exc:
                errors[name] = f"Cross-validation unavailable: {type(exc).__name__}"
        fold_scores[name] = vals
        cv_mean = float(vals.mean()) if len(vals) else np.nan
        row = {
            "Model": name, **test_metrics,
            "Training score": train_metrics[primary],
            "CV mean": cv_mean,
            "CV SD": float(vals.std(ddof=1)) if len(vals) > 1 else np.nan,
            "Train − CV gap": train_metrics[primary] - cv_mean,
            "Train − holdout gap": train_metrics[primary] - test_metrics[primary],
            "Fit time (s)": duration,
        }
        rows.append(row)
        fitted[name] = model
    if not fitted:
        raise ValueError("No models could be trained with the selected features.")
    metrics = pd.DataFrame(rows).sort_values(["CV mean", primary], ascending=False, na_position="last").reset_index(drop=True)
    result = (metrics, fitted, X_test, y_test, encoder)
    details = {"X_train": X_train, "y_train": y_train, "fold_scores": fold_scores,
               "folds": actual_folds if cv is not None else 0, "primary": primary, "errors": errors}
    return (*result, details) if return_details else result
