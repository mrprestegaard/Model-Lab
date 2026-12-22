<div align="center">

# 🧪 ModelLab

### Interactive Machine Learning Studio

**Explore your data. Engineer features. Compare models. Make predictions.**

![Python](https://img.shields.io/badge/Python-30243F?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-7854AD?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-7854AD?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Version](https://img.shields.io/badge/Release-v1.7-E6DCF6?style=for-the-badge&labelColor=30243F)

<!-- Replace STREAMLIT_APP_URL with the exact URL of the deployed Streamlit app. -->
**[🚀 Launch ModelLab on Streamlit](https://model-lab-muhwxfjnn97mcs2vwyjyw4.streamlit.app/)**

*An independent data science portfolio project by Madeline Prestegaard.*

</div>

---

## About ModelLab

ModelLab is an interactive application that brings the machine learning workflow out of the notebook and into an accessible, visual workspace. Upload a CSV or try a built-in example to explore your data, train classification or regression models, compare their performance, investigate statistical relationships, and generate predictions — without writing code.

I built ModelLab to showcase the intersection of **data science, statistical modeling, software development, and practical machine learning deployment.** The focus is not just on generating predictions, but on understanding how reliable those predictions are and what the data can tell us.

## Explore the studio

| Workspace | What you can do |
| :--- | :--- |
| 📊 **Explore** | Identify missing values, review feature types, and visualize data distributions. |
| 🛠️ **Feature Engineering** | Create reusable numeric and text transformations, preview a training-only sample, and automatically apply the fitted recipe to new prediction data. |
| 📈 **Evaluate** | Compare model accuracy and error, view leaderboards, inspect predictions, and assess potential overfitting. |
| 🔬 **Diagnostics** | Investigate regression residuals, statistical assumptions, classification probabilities, and calibration. |
| 💡 **Explain** | Discover which features contribute most to predictive performance through permutation importance. |
| 🎯 **Predict** | Enter values manually for a new prediction, or score an entire CSV file and export results. |
| 🧠 **Neural Networks** | Design a small feedforward network, inspect training and validation loss, compare holdout performance, and generate predictions. |

Charts are styled in ModelLab's lavender palette and include the attribution *Visual created using ModelLab* in downloadable images.

## Modeling capabilities

| Classification — predict a category | Regression — predict a number |
| :--- | :--- |
| Logistic Regression | Ordinary Least Squares (OLS) |
| Decision Tree | Ridge, Lasso & Elastic Net |
| Random Forest | Random Forest |
| Gradient Boosting | Gradient Boosting |
| Histogram Gradient Boosting | Histogram Gradient Boosting |
| SGD Classifier | SGD Regressor |

Both problem types also include a simple baseline model, so users can assess whether a more complex algorithm adds predictive value.

### Beyond a model leaderboard

- **Model evaluation:** Accuracy, precision, recall, F1, and confusion matrices for classification; MAE, RMSE, R², and actual-versus-predicted plots for regression.
- **Statistical diagnostics:** Residual distributions, Q–Q plots, normality screening, and OLS coefficient statistics, VIF, Breusch–Pagan testing, and Cook's distance when applicable.
- **Probability diagnostics:** ROC and precision–recall curves, calibration plots, Brier score, and log loss.
- **Validation:** Optional cross-validation, a shared holdout, and a training-versus-validation gap to screen for potential overfitting.

## New in v1.6 — Feature Engineering Studio

The studio introduces a reusable feature recipe editor for tabular data. Create up to 20 transformations using original input fields, name new features, preview an illustrative training-only sample, and select engineered features alongside or instead of the original fields.

| Transformation | Example |
| :--- | :--- |
| Custom, equal-width and quantile buckets | Fare → Fare_Bucket |
| Extract first letters or first number | Cabin → Cabin_Deck, Cabin_Number |
| Split text or extract between literal delimiters | Name → Title |
| Group rare/unseen categories | Ticket → Ticket_Grouped |
| Missing-value indicator and string length | Cabin → Cabin_Missing |
| Sum with offset, ratio, log1p and numeric flag | SibSp + Parch + 1 → Family_Size |

**Example: Titanic-style prediction workflow**

1. Select the correct classification target (Survived) and open Feature Engineering.
2. Create Fare_Bucket using a custom or quantile rule; create Cabin_Deck using Extract first letters.
3. Optionally add Cabin_Missing or Title. Select these engineered fields in the sidebar; exclude identifiers and high-cardinality originals that are not needed directly.
4. Train selected models or train a neural network independently. Every final estimator and CV fold fits its own bucketing and rare-category mappings on its training rows, never the holdout or prediction data.
5. Open Predict (or the neural prediction section), and upload a new raw CSV with the required original fields (e.g., Fare and Cabin). The fitted pipeline generates the engineered inputs automatically. A target column is not required for prediction.
6. Export the predictions. For a submission requiring PassengerId and Survived, retain those identifiers from the original CSV and rename the prediction column as appropriate.

Prediction exports retain original columns and append recomputed selected engineered features, class probabilities (classification), and predictions; any supplied engineered fields with the same names are replaced by freshly computed values. Existing prediction/probability output columns must be removed first. Manual prediction inputs and downloaded input templates use the original fields. Fitted rule settings are visible beside predictions. Recipe edits or changes to data/feature selection invalidate trained results. Model weights and fitted mappings are session-local; exporting the recipe specification JSON does not export or reload a trained model.

Performance safeguards: at most 20 rules, 50 selected model features, 50 distinct required original inputs, at most 20 buckets and 100 observed training categories per selected categorical feature. Original high-cardinality categorical fields are excluded by default but can be used as sources for derived features. Rules use original columns only (no chaining); missing values, unknown categories and zero denominators are handled explicitly. Bins span all finite values and may merge when boundaries repeat. Permutation importance now operates on original inputs and their dependent engineered features together. Existing neural resource limits and the 80/20 holdout + seed 52 interface defaults remain in place.

## Neural Network Studio (introduced in v1.5)

A separate, on-demand workspace for building feedforward neural networks for classification and regression. No neural network trains until the user clicks **Train neural network**. Traditional model training is unchanged.

- **Design:** Choose 1–3 hidden layers, 4–64 neurons per layer, ReLU/Tanh/Sigmoid activation, learning rate, batch size, and L2 regularization.
- **Training:** CPU-based Adam optimizer, up to 50 epochs, 5,000 training rows by default (adjustable up to 20,000), early stopping on separate validation loss, and best-checkpoint restoration when enabled.
- **Understand:** View an architecture diagram, training/validation loss history, selected epoch, elapsed time, holdout metrics, and confusion matrix or actual-versus-predicted plot.
- **Compare & use:** Compare with traditional models on the same holdout when trained, then generate manual or batch predictions and export charts/results.
- **Resource safeguards:** Limit encoded features to 256, parameters to 30,000, validation rows to 3,000, and native compute threads to one. A work-budget check rejects excessive combinations; a soft 45-second training budget is checked between epochs. This is not a hard process timeout, and final holdout scoring adds time. Neural batch prediction accepts up to 20,000 rows.

In a local test with 200,000 synthetic classification rows, a 32 → 16 network (929 parameters), 30 requested epochs and 80/20 holdout completed training and full 40,000-row holdout evaluation in about **1.04 seconds** (5,000 training rows), or **1.44 seconds** (10,000 training rows). These are small-network engine benchmarks, not guaranteed Streamlit Cloud timings.

## Built with scalability in mind

Version 1.4 introduces selective model training, on-demand statistical calculations, efficient tab navigation, and batched predictions. Users can choose the appropriate amount of computation for their analysis.

| Training mode | Maximum training sample | Best for |
| :--- | ---: | :--- |
| ⚡ Quick Explore | 10,000 rows | Initial experimentation |
| ⚖️ Balanced (default) | 50,000 rows | Everyday modeling |
| 🗄️ Full Dataset | All eligible training rows | Larger, more complete analyses |

With a fixed configuration, each mode evaluates against the same holdout partition. Sampling occurs only within the training partition.

The interface defaults to an **80/20 train–holdout split**, random seed **52**, and optional cross-validation switched off. Users can adjust these settings as needed.

### A real performance benchmark

On a synthetic 200,000-row classification dataset, using three selected models:

| Mode | Training + evaluation | Peak process memory |
| :--- | ---: | ---: |
| Full Dataset | 4.24 seconds | 242 MiB |
| Balanced | 2.51 seconds | 188 MiB |

Balanced mode reduced measured runtime by approximately **41%** and peak process memory by **22%** in this benchmark.

*Local engine benchmark using Python 3.12 and scikit-learn 1.8.0, nine features, no cross-validation, and the original 75/25 split. This is not a Streamlit Cloud benchmark or a performance guarantee; data complexity, model selection, and hosting resources affect results.*

## How to get started

1. Open the Streamlit application linked above.
2. Choose Classification or Regression, then upload a CSV or use a built-in demo.
3. Select your target; optionally create features in Feature Engineering, then select modeling features, training mode, and models.
4. Click **Train selected models**, explore your results, and run diagnostics when needed.
5. Navigate to **Predict** to test new inputs or export batch predictions. Alternatively, open **Neural Networks** and train a network independently.

## Behind the project

**Python · Streamlit · pandas · NumPy · scikit-learn · SciPy · Matplotlib**

This project demonstrates the complete tabular machine learning workflow: data exploration, training-only preprocessing, reproducible validation, statistical interpretation, explainability, prediction, and resource-aware application design.

<details>
<summary><strong>Repository structure & local setup</strong></summary>

| File | Role |
| :--- | :--- |
| `app.py` | Interactive Streamlit interface |
| `engine.py` | Model training and evaluation |
| `diagnostics.py` | Statistical diagnostics |
| `performance.py` | Sampling, bounded data loading, and batch inference |
| `benchmark.py` | Reproducible synthetic performance tests |
| `feature_engineering.py` | Cloneable, training-only feature recipe transformer |
| `feature_ui.py` | Feature recipe editor and original-field prediction inputs |
| `neural.py` | CPU-bounded neural training and inference |
| `neural_ui.py` | Independent Neural Network Studio interface |
| `requirements.txt` | Python dependencies |
| `tests/` | Automated tests |
| `.streamlit/config.toml` | Application theme |

From the repository root, with Python 3.11 or 3.12:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run the automated tests:

```bash
python -m unittest discover -s tests -v
```

Reproduce the synthetic benchmark:

```bash
python benchmark.py --rows 200000 --mode "Full Dataset"
python benchmark.py --rows 200000 --mode "Balanced"
```

Streamlit 1.55 or newer is required by the current application. The v1.6 release passed 21 local automated tests, including feature replay and leakage checks. No PyTorch or TensorFlow dependency is required.

</details>

<details>
<summary><strong>Methodology, safeguards & limitations</strong></summary>

- Model training and cross-validation fit preprocessing on training observations only, reducing leakage risk. Users should still exclude identifiers, post-outcome variables, and other leakage features.
- The random split assumes independent observations; time-dependent or grouped data need different validation strategies. Reserve an untouched final test set after model selection.
- Overfitting flags use a train–CV score-gap heuristic, not a formal statistical test. Neural training uses an additional validation partition within the original training split and fits preprocessing on the sampled training rows only. Neural loss is measured on a fixed training sample and independent validation rows; regression loss uses standardized target values. Model defaults are illustrative; hyperparameter tuning is not included.
- Classical OLS inference is conditional on the fitted training design and its assumptions; inference is withheld for unsuitable or excessively large designs. Probability estimates are not recalibrated. Feature importance and coefficients do not establish causation.
- Input safeguards include 200,000 rows, a 50 MB CSV upload limit, 160 MiB parsed-data limit, 100 total columns, 50 selected features, 100 categories per categorical feature, and 20 target classes. These are safeguards, not a guarantee that every permitted dataset will train successfully.
- Public demo: use only public, synthetic, or non-sensitive data. ModelLab is intended for education and exploration, not high-stakes decisions.

</details>

## What's next

- Hyperparameter optimization
- Learning curves and model stability analysis
- Model export and persistence

---

<div align="center">

**Madeline Prestegaard**  
Data Analyst | M.S. Data Science

*Bringing statistical thinking, machine learning, and accessible application design together.*

</div>
