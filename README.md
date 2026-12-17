# ModelLab — Machine Learning Studio

A Streamlit application for tabular supervised learning. Explore CSV data, compare baseline and random forest models on a shared holdout, inspect permutation importance, and export batch predictions.

## Run locally

Python 3.11 recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Methodology

Numeric median imputation and scaling; categorical mode imputation and one-hot encoding. Preprocessing is fitted only on training data. Classification uses stratified random splitting and weighted F1; regression uses MAE, RMSE and R². Built-in examples are scikit-learn's breast cancer and diabetes datasets, for demonstration only, not clinical use.

## Limitations

Random holdouts assume independent rows. Time series and grouped observations require different splitting strategies. Users must exclude identifiers, post-outcome features and other leakage. Holdout comparison is exploratory; reserve a separate final test set after model selection. Probabilities are not calibrated. No authentication or persistent storage. Avoid uploading confidential data to public deployments.

## Tests

```bash
python -m unittest discover -s tests
```

## Deployment

Push this directory to a new GitHub repository. In Streamlit Community Cloud, connect the repository and select `app.py` as the entry point.

## Roadmap

Cross-validation, hyperparameter tuning, precision-recall curves, calibration, drift monitoring, and model cards.
