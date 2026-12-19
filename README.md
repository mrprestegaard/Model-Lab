# ModelLab — Interactive Machine Learning Studio

**v1.4 | Performance & Scalability**

ModelLab is a Streamlit application for exploratory data analysis, supervised learning, evaluation, statistical diagnostics, explainability, and inference using custom tabular data.

## What's new in v1.4

- Up to 200,000 CSV rows, subject to 50 MB upload, 160 MiB parsed-frame and feature/category limits.
- Quick Explore (10,000 training rows), Balanced (50,000), and Full Dataset (all eligible training rows).
- Reproducible sampling after the train–holdout split; all modes compare against the same full holdout at fixed dataset, target, seed and split.
- Model selection, optional CV (off by default), planned fit count, and bounded native CPU threads.
- Histogram Gradient Boosting and SGD for classification and regression; traditional models retained.
- Parse uploaded data and profile it once per session upload. Clear prior models when configuration changes.
- Lazy navigation: only the active tab executes. Statistical diagnostics, permutation importance, model training and prediction run after a button press.
- Sample large scatter plots and Q–Q plots; retain full-holdout predictive metrics. Compute permutation importance on up to 5,000 holdout rows with 3 repeats.
- Batch prediction in chunks of 5,000 rows; export all predictions, preview first 100.
- Report parsed-data memory, actual training/holdout sample counts, and model fit times.
- Keep lavender theme, existing diagnostic types, and chart attribution: Visual created using ModelLab.

## Workflow

1. Select problem type, upload a CSV or use a built-in demo, and choose features/target.
2. Start with Balanced mode or Quick Explore, select models, and train.
3. Enable CV when model selection needs a more robust estimate; reserve a separate untouched final test set.
4. Open Evaluate, Diagnostics, Explain, or Predict. Choose the model to inspect in the sidebar.
5. Click Calculate statistical diagnostics, Calculate importance, or Generate prediction(s) when needed.

## Modeling and safeguards

Random splits presume independent rows; grouped or temporal data require alternative validation. Preprocessing is fit on training observations within each CV fold. Categorical features use sparse dropped-reference one-hot encoding where supported, except histogram boosting, which uses compact ordinal codes and native categorical handling (unseen values are treated as missing). Fixed regularization and tree settings are illustrative; Lasso and Elastic Net depend on target scale. Training–CV gap >= 0.10 is only a screening heuristic.

Classification probability diagnostics are class-v-rest; probabilities are not calibrated. Shapiro–Wilk and diagnostic plots are descriptive. Classical OLS inference uses the model's fitted training sample and is withheld above 150 encoded features or 3 million design cells, or for rank-deficient designs. It ignores preprocessing and model-selection uncertainty. Neither importance nor coefficients establish causation.

A 200,000-row file is not a guarantee of successful cloud training. Preview and full dataset modes are bounded by memory, feature count (50), category cardinality (100 per selected categorical feature), target classes (20), upload size, encoded dimensionality, and hosting resources. Random forests are bounded to depth 16, minimum leaf size 3, and 100 trees. CV is sequential and native thread pools are limited during fitting. Prediction exports are capped at 60 MiB. Public deployments must use public, non-sensitive or synthetic data.

## Synthetic benchmark

Python 3.12, scikit-learn 1.8.0; execution environment, not Streamlit Cloud. Eight numeric and one low-cardinality categorical feature; three selected models; no CV; fixed 75/25 random split. Peak RSS includes the entire Python process.

| Rows | Mode | Task | Training rows | Holdout | Engine wall time | Peak RSS |
|---:|---|---|---:|---:|---:|---:|
| 10,000 | Full | Classification | 7,500 | 2,500 | 0.402 s | 137.0 MiB |
| 50,000 | Full | Classification | 37,500 | 12,500 | 1.214 s | 160.3 MiB |
| 100,000 | Full | Classification | 75,000 | 25,000 | 2.041 s | 187.6 MiB |
| 200,000 | Full | Classification | 150,000 | 50,000 | 4.244 s | 242.1 MiB |
| 200,000 | Balanced | Classification | 50,000 | 50,000 | 2.506 s | 188.2 MiB |
| 200,000 | Full | Regression | 150,000 | 50,000 | 2.755 s | 247.5 MiB |

Classification: dummy prior, logistic regression and histogram gradient boosting. Regression: dummy mean, ridge and histogram gradient boosting. Timing excludes CSV upload, browser rendering and concurrent sessions. Actual timings depend on hardware and data.

Reproduce with:
```bash
python benchmark.py --rows 200000 --mode "Full Dataset"
python benchmark.py --rows 200000 --mode "Balanced"
python benchmark.py --rows 200000 --mode "Full Dataset" --task Regression
```

## Local setup

Python 3.11 or 3.12 recommended.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
python -m unittest discover -s tests -v
```

Streamlit >= 1.55 is required for state-tracking lazy tabs.

## Repository

- `app.py` — Streamlit interface
- `engine.py` — model training and evaluation
- `performance.py` — bounded data ingestion, sampling and batched inference
- `diagnostics.py` — statistical diagnostics
- `benchmark.py` — reproducible synthetic performance benchmarks
- `requirements.txt` — dependencies
- `tests/` — automated checks
- `.streamlit/config.toml` — existing lavender theme

Neural Network Studio is planned separately. ModelLab is an independent educational portfolio project, not a production or high-stakes decision system.
