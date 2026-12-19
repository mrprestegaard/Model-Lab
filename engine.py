"""Train selected supervised models with bounded memory and leakage-safe validation."""
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso, ElasticNet, SGDClassifier, SGDRegressor
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
    log_loss, mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from performance import sample_positions, predict_in_batches, MAX_FEATURES, MAX_CATEGORIES


def demo(task):
    return (load_breast_cancer(as_frame=True) if task == "Classification"
            else load_diabetes(as_frame=True)).frame


def clean_inputs(X, features=None):
    X = (X[features] if features is not None else X).copy()
    numeric = X.select_dtypes(include="number").columns
    if len(numeric):
        X[numeric] = X[numeric].replace([np.inf, -np.inf], np.nan)
    return X


def make_models(task, seed):
    if task == "Classification":
        return {
            "Dummy (prior)": DummyClassifier(strategy="prior"),
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "SGD Classifier": SGDClassifier(loss="log_loss", max_iter=1000, random_state=seed),
            "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=seed),
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=16, min_samples_leaf=3, random_state=seed, n_jobs=1),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=seed),
            "Histogram Gradient Boosting": HistGradientBoostingClassifier(max_iter=100, early_stopping=True, random_state=seed),
        }
    return {
        "Dummy (mean)": DummyRegressor(strategy="mean"),
        "Ordinary Least Squares": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1, solver="lsqr"),
        "Lasso Regression": Lasso(alpha=1, max_iter=10000),
        "Elastic Net": ElasticNet(alpha=1, l1_ratio=.5, max_iter=10000),
        "SGD Regressor": TransformedTargetRegressor(regressor=SGDRegressor(max_iter=1000, random_state=seed), transformer=StandardScaler()),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=16, min_samples_leaf=3, random_state=seed, n_jobs=1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=seed),
        "Histogram Gradient Boosting": HistGradientBoostingRegressor(max_iter=100, early_stopping=True, random_state=seed),
    }


def scores(model, X, y, task, n_classes=None, *, p=None):
    p = predict_in_batches(model, X) if p is None else p
    if task == "Classification":
        return {
            "Accuracy": accuracy_score(y, p),
            "Balanced accuracy": balanced_accuracy_score(y, p),
            "Precision (weighted)": precision_score(y, p, average="weighted", zero_division=0),
            "Recall (weighted)": recall_score(y, p, average="weighted", zero_division=0),
            "F1 (weighted)": f1_score(y, p, average="weighted", zero_division=0),
            "Log loss": log_loss(y, predict_in_batches(model,X,probability=True), labels=np.arange(n_classes)),
        }
    return {
        "MAE": mean_absolute_error(y,p),
        "RMSE": mean_squared_error(y,p)**.5,
        "R²": r2_score(y,p),
        "Mean error (actual − predicted)": float(np.mean(np.asarray(y)-p)),
    }


def train(df, target, features, task, test_size=.25, seed=42, folds=3, *,
          return_details=False, selected_models=None, max_train_rows=None):
    """Split before sampling, fit selected models, and evaluate a common untouched holdout.

    Every fitted model and CV fold learns its own preprocessing from training rows.
    The optional cap applies ONLY to training rows, not the common holdout.
    """
    if target in features or not features or len(set(features)) != len(features):
        raise ValueError("Select distinct input features and exclude the target.")
    if len(features) > MAX_FEATURES:
        raise ValueError(f"Select at most {MAX_FEATURES} features.")
    data = df.loc[df[target].notna(),features+[target]]
    if len(data) < 12:
        raise ValueError("At least 12 labeled rows are needed.")
    y = data[target]
    encoder = None
    if task == "Classification":
        encoder = LabelEncoder()
        y = encoder.fit_transform(y.astype(str))
        n_classes = len(encoder.classes_)
        if not 2 <= n_classes <= 20 or np.bincount(y).min() < 2:
            raise ValueError("Classification needs 2–20 classes with at least two labeled rows each.")
    else:
        n_classes = None
        y = pd.to_numeric(y,errors="raise").to_numpy()
        if not np.isfinite(y).all() or np.unique(y).size < 2:
            raise ValueError("Regression needs a finite, nonconstant numeric target.")

    train_idx,test_idx = train_test_split(np.arange(len(data)),test_size=test_size,random_state=seed,
                                           stratify=y if encoder is not None else None)
    available_train = len(train_idx)
    if encoder is not None and (len(np.unique(y[train_idx]))!=n_classes or len(np.unique(y[test_idx]))!=n_classes):
        raise ValueError("Each class must occur in both partitions; adjust the split or add data.")
    pos=sample_positions(y[train_idx],max_train_rows,seed,encoder is not None)
    train_idx=train_idx[pos]
    X_train=clean_inputs(data.iloc[train_idx],features)
    X_test=clean_inputs(data.iloc[test_idx],features)
    y_train,y_test=y[train_idx],y[test_idx]
    del data
    if X_train.isna().all().any():
        raise ValueError("Remove features with no observed training values or use a larger sample.")
    if encoder is None and (np.unique(y_train).size<2 or np.unique(y_test).size<2):
        raise ValueError("Regression needs variation in both partitions.")
    numeric=X_train.select_dtypes(include="number").columns.tolist()
    categorical=[c for c in features if c not in numeric]
    if any(X_train[c].nunique()>MAX_CATEGORIES for c in categorical):
        raise ValueError(f"Remove categorical features with more than {MAX_CATEGORIES} observed training values.")
    available=make_models(task,seed)
    chosen=list(available) if selected_models is None else list(dict.fromkeys(selected_models))
    if not chosen or any(n not in available for n in chosen):
        raise ValueError("Select at least one valid model.")

    def numerical():
        return Pipeline([("impute",SimpleImputer(strategy="median",keep_empty_features=True)),
                         ("scale",StandardScaler())])
    prep=ColumnTransformer([
        ("num",numerical(),numeric),
        ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent",keep_empty_features=True)),
                         ("encode",OneHotEncoder(handle_unknown="ignore",drop="first"))]),categorical),
    ],sparse_threshold=1.0)
    # Histogram boosting uses a compact ordinal representation, with explicit categorical masks.
    # Unknown categories are encoded as -1 and treated as missing by histogram boosting.
    hist_prep=ColumnTransformer([
        ("num",SimpleImputer(strategy="median",keep_empty_features=True),numeric),
        ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent",keep_empty_features=True)),
                         ("encode",OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1))]),categorical),
    ])
    actual_folds=min(int(folds),len(X_train)//2)
    if encoder is not None:
        actual_folds=min(actual_folds,int(np.bincount(y_train,minlength=n_classes).min()))
    cv=None
    if actual_folds>=2:
        cv=(StratifiedKFold(n_splits=actual_folds,shuffle=True,random_state=seed) if encoder is not None
            else KFold(n_splits=actual_folds,shuffle=True,random_state=seed))
    primary="F1 (weighted)" if encoder is not None else "R²"
    scoring="f1_weighted" if encoder is not None else "r2"
    rows,fitted,fold_scores,errors,holdout_predictions=[],{},{},{},{}
    # Single-threaded native libraries and forests for resource-constrained hosts.
    with threadpool_limits(limits=1):
        for name in chosen:
            estimator=available[name]
            transformer=prep
            if name=="Histogram Gradient Boosting":
                estimator.set_params(categorical_features=[False]*len(numeric)+[True]*len(categorical))
                transformer=hist_prep
            model=Pipeline([("prep",clone(transformer)),("model",estimator)])
            try:
                start=perf_counter()
                model.fit(X_train,y_train)
                duration=perf_counter()-start
                train_p=predict_in_batches(model,X_train)
                train_score=f1_score(y_train,train_p,average="weighted",zero_division=0) if encoder is not None else r2_score(y_train,train_p)
                test_p=predict_in_batches(model,X_test)
                test_metrics=scores(model,X_test,y_test,task,n_classes,p=test_p)
                del train_p
            except Exception as exc:
                errors[name]=f"Training/evaluation failed: {type(exc).__name__}"
                continue
            vals=np.array([])
            if cv is not None:
                try:
                    vals=cross_val_score(model,X_train,y_train,cv=cv,scoring=scoring,n_jobs=1,error_score="raise")
                    if not np.isfinite(vals).all():
                        vals=np.array([])
                        errors[name]="CV produced an undefined score."
                except Exception as exc:
                    errors[name]=f"Cross-validation unavailable: {type(exc).__name__}"
            fold_scores[name]=vals
            cv_mean=float(vals.mean()) if len(vals) else np.nan
            rows.append({"Model":name,**test_metrics,"Training score":train_score,
                         "CV mean":cv_mean,"CV SD":float(vals.std(ddof=1)) if len(vals)>1 else np.nan,
                         "Train − CV gap":train_score-cv_mean,
                         "Train − holdout gap":train_score-test_metrics[primary],"Fit time (s)":duration})
            fitted[name]=model
            holdout_predictions[name]=test_p
    if not fitted:
        raise ValueError("No selected models could be trained. Check the dataset and feature types.")
    metrics=pd.DataFrame(rows).sort_values(["CV mean",primary],ascending=False,na_position="last").reset_index(drop=True)
    result=(metrics,fitted,X_test,y_test,encoder)
    details={"X_train":X_train,"y_train":y_train,"fold_scores":fold_scores,
             "folds":actual_folds if cv is not None else 0,"primary":primary,"errors":errors,
             "available_train_rows":available_train,"training_rows":len(X_train),"holdout_rows":len(X_test),
             "holdout_predictions":holdout_predictions}
    return (*result,details) if return_details else result
