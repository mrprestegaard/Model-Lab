<div align="center">

# 🧪 ModelLab

### Interactive Machine Learning Studio

**Explore your data. Compare models. Understand results. Make predictions.**

![Python](https://img.shields.io/badge/Python-30243F?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-7854AD?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-7854AD?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Version](https://img.shields.io/badge/Release-v1.4-E6DCF6?style=for-the-badge&labelColor=30243F)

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
| 📈 **Evaluate** | Compare model accuracy and error, view leaderboards, inspect predictions, and assess potential overfitting. |
| 🔬 **Diagnostics** | Investigate regression residuals, statistical assumptions, classification probabilities, and calibration. |
| 💡 **Explain** | Discover which features contribute most to predictive performance through permutation importance. |
| 🎯 **Predict** | Enter values manually for a new prediction, or score an entire CSV file and export results. |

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
3. Select your target, features, training mode, and models.
4. Click **Train selected models**, explore your results, and run diagnostics when needed.
5. Navigate to **Predict** to test new inputs or export batch predictions.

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

Streamlit 1.55 or newer is required by the current application. The v1.4 release passed 11 local automated tests.

</details>

<details>
<summary><strong>Methodology, safeguards & limitations</strong></summary>

- Model training and cross-validation fit preprocessing on training observations only, reducing leakage risk. Users should still exclude identifiers, post-outcome variables, and other leakage features.
- The random split assumes independent observations; time-dependent or grouped data need different validation strategies. Reserve an untouched final test set after model selection.
- Overfitting flags use a train–CV score-gap heuristic, not a formal statistical test. Model defaults are illustrative; hyperparameter tuning is not included.
- Classical OLS inference is conditional on the fitted training design and its assumptions; inference is withheld for unsuitable or excessively large designs. Probability estimates are not recalibrated. Feature importance and coefficients do not establish causation.
- Input safeguards include 200,000 rows, a 50 MB CSV upload limit, 160 MiB parsed-data limit, 100 total columns, 50 selected features, 100 categories per categorical feature, and 20 target classes. These are safeguards, not a guarantee that every permitted dataset will train successfully.
- Public demo: use only public, synthetic, or non-sensitive data. ModelLab is intended for education and exploration, not high-stakes decisions.

</details>

## What's next

- Neural Network Studio — a separate, on-demand workspace
- Hyperparameter optimization
- Learning curves and model stability analysis
- Model export and persistence

---

<div align="center">

**Madeline Prestegaard**  
Data Analyst | M.S. Data Science

*Bringing statistical thinking, machine learning, and accessible application design together.*

</div>
