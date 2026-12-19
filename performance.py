"""Bounded CSV reads and reproducible sampling for ModelLab."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

MAX_ROWS = 200_000
MAX_COLUMNS = 100
MAX_UPLOAD_MB = 50
MAX_FRAME_MB = 160
MAX_FEATURES = 50
MAX_CATEGORIES = 100
BATCH_ROWS = 5_000
MAX_PREDICTION_ROWS = 200_000
MODE_LIMITS = {"Quick Explore": 10_000, "Balanced": 50_000, "Full Dataset": None}


def memory_mb(df):
    return float(df.memory_usage(index=True, deep=True).sum() / 1024**2)


def read_csv_bounded(file, *, max_rows=MAX_ROWS, min_columns=2):
    """Reject excessive input rather than silently truncate."""
    if getattr(file, "size", None) is not None and file.size > MAX_UPLOAD_MB * 1024**2:
        raise ValueError(f"CSV files are limited to {MAX_UPLOAD_MB} MB.")
    file.seek(0)
    header = pd.read_csv(file, nrows=0)
    if len(header.columns) > MAX_COLUMNS:
        raise ValueError(f"Select no more than {MAX_COLUMNS} columns before upload.")
    file.seek(0)
    df = pd.read_csv(file, nrows=max_rows+1)
    if len(df) > max_rows:
        raise ValueError(f"CSV has more than {max_rows:,} rows; sample or filter it first.")
    if df.empty or len(df.columns) < min_columns:
        raise ValueError("Provide a nonempty CSV with the required number of columns.")
    if memory_mb(df) > MAX_FRAME_MB:
        raise ValueError(f"Parsed dataset exceeds {MAX_FRAME_MB} MiB. Remove unused columns or sample your data.")
    return df


def profile_dataset(df):
    missing = df.isna().sum()
    profile = pd.DataFrame({"Type": df.dtypes.astype(str),
                            "Missing %": missing/len(df)*100,
                            "Unique": df.nunique()})
    return profile, int(missing.sum()), memory_mb(df)


def sample_positions(y, limit, seed=42, stratify=False):
    y = np.asarray(y)
    n = len(y)
    if limit is None or n <= limit:
        return np.arange(n)
    if limit < 2:
        raise ValueError("Sample limit must be at least two.")
    if stratify:
        labels, counts = np.unique(y, return_counts=True)
        if counts.min() < 2 or limit < len(labels) or n-limit < len(labels):
            # Deterministically reserve one observation per class, then sample the rest.
            rng = np.random.default_rng(seed)
            reserve = np.array([rng.choice(np.flatnonzero(y == c)) for c in labels])
            if len(reserve) > limit:
                raise ValueError("Sample too small to represent every class.")
            pool = np.setdiff1d(np.arange(n), reserve, assume_unique=True)
            return rng.permutation(np.r_[reserve, rng.choice(pool, limit-len(reserve), replace=False)])
    pos, _ = train_test_split(np.arange(n), train_size=limit, random_state=seed,
                              stratify=y if stratify else None)
    if stratify and len(np.unique(np.asarray(y)[pos])) != len(np.unique(y)):
        # A very uncommon class can round to zero in the stratified allocation.
        rng = np.random.default_rng(seed)
        reserve = np.array([rng.choice(np.flatnonzero(y == c)) for c in np.unique(y)])
        pool = np.setdiff1d(np.arange(n), reserve, assume_unique=True)
        return rng.permutation(np.r_[reserve, rng.choice(pool, limit-len(reserve), replace=False)])
    return pos


def plot_positions(n, limit=5_000, seed=42):
    return (np.arange(n) if n <= limit else
            np.sort(np.random.default_rng(seed).choice(n, limit, replace=False)))


def predict_in_batches(model, X, *, probability=False, batch_size=BATCH_ROWS):
    """Bound temporary preprocessing matrices; return all predictions in row order."""
    fn = model.predict_proba if probability else model.predict
    if len(X) == 0:
        raise ValueError("Prediction input is empty.")
    return np.concatenate([fn(X.iloc[i:i+batch_size]) for i in range(0, len(X), batch_size)])
