# 🔬 ModelLab

### An Interactive Machine Learning Studio

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

**From raw data to actionable predictions — all within a single application.**

ModelLab is an interactive, end-to-end machine learning platform designed to simplify dataset exploration, model experimentation, performance evaluation, and predictive inference.

Built with Python and Streamlit, ModelLab bridges the gap between traditional notebook-based data science workflows and accessible, deployable machine learning applications.

---

## 🚀 Live Application
Deployment Status: Temporarily Offline

The public Streamlit deployment is temporarily disabled while security, input validation, and resource management enhancements are being implemented.

ModelLab remains fully available as an open-source project and can be run locally using the installation instructions below.

Public deployment will resume following additional development and testing.

[**Launch ModelLab →**](https://model-lab-muhwxfjnn97mcs2vwyjyw4.streamlit.app/)

![Deployment](https://img.shields.io/badge/Deployment-Temporarily_Offline-orange?style=for-the-badge)

No local installation required. Upload a dataset, configure a model, and start exploring.

---

## 🎯 Project Motivation

Machine learning extends far beyond training a model. A successful predictive solution requires thoughtful data exploration, consistent preprocessing, reliable evaluation, interpretability, and a practical mechanism for generating predictions.

ModelLab was developed to bring these components together into a reusable, interactive application that supports both classification and regression workflows.

The project emphasizes:

- Reproducible machine learning workflows
- Modular application architecture
- Data leakage prevention
- Model interpretability
- Accessible predictive analytics
- Continuous development and testing

---

## ✨ Application Features

### 📊 Explore — Understand Your Data

- Upload custom CSV datasets or explore built-in sample datasets.
- Examine dataset dimensions, data types, and descriptive statistics.
- Identify missing values and unique feature values.
- Explore numerical and categorical distributions.
- Select relevant features and prediction targets.

### ⚙️ Train — Build Predictive Models

- Support for classification and regression problems.
- Configurable train-test splits and random seeds.
- Automated preprocessing of numerical and categorical features.
- Train and compare multiple machine learning algorithms.
- Consistent preprocessing through Scikit-learn pipelines.

### 📈 Evaluate — Measure Model Performance

Compare predictive models using appropriate evaluation metrics.

| Classification | Regression |
|---|---|
| Accuracy | Mean Absolute Error |
| F1 Score | Root Mean Squared Error |
| Classification performance | R² Score |

Evaluate model performance on held-out data rather than relying exclusively on training performance.

### 🔍 Explain — Understand Model Behavior

- Analyze permutation-based feature importance.
- Identify influential predictive variables.
- Investigate how model performance changes when feature information is disrupted.
- Support more transparent interpretation of machine learning results.

### 🔮 Predict — Turn Models into Decisions

Generate predictions using two complementary inference methods:

**Interactive Predictions**

Dynamically generated input forms allow users to enter feature values directly into the application. Input fields adapt to the uploaded dataset, including numerical fields and categorical dropdowns.

**Batch Predictions**

Upload a new CSV dataset, apply the trained model, and export prediction results for multiple observations.

Classification models additionally return estimated class probabilities.

---

## 🧠 Supported Machine Learning Models

| Algorithm | Problem Type | Approach |
|---|---|---|
| Logistic Regression | Classification | Linear |
| Random Forest Classifier | Classification | Ensemble |
| Ridge Regression | Regression | Regularized linear |
| Random Forest Regressor | Regression | Ensemble |

ModelLab provides both linear and nonlinear modeling approaches, allowing users to investigate differences in predictive performance and feature relationships.

---

## 🏗️ Machine Learning Architecture

```mermaid
flowchart TD
    A[Raw Dataset] --> B[Exploratory Data Analysis]
    B --> C[Feature and Target Selection]
    C --> D[Train-Test Split]
    D --> E[Training Data]
    D --> F[Held-Out Test Data]
    E --> G[Fit Preprocessing Pipeline]
    G --> H[Model Training]
    H --> I[Trained ML Pipeline]
    F --> J[Model Evaluation]
    I --> J
    I --> K[Feature Importance]
    I --> L[Predictive Inference]
    M[Manual Input or CSV] --> L
    L --> N[Prediction Results]
```

### Preprocessing Pipeline

| Feature Type | Transformation |
|---|---|
| Numerical | Missing value imputation and standardization |
| Categorical | Missing value imputation and one-hot encoding |
| New observations | Transformation using the fitted preprocessing pipeline |

Preprocessing transformations are fitted on training data only, reducing the risk of data leakage and maintaining consistency between training and inference.

---

## 📂 Repository Structure

```text
ModelLab/
├── app.py
├── engine.py
├── requirements.txt
├── README.md
├── .gitignore
├── tests/
│   └── test_engine.py
└── .github/
    └── workflows/
        └── tests.yml
```

| Component | Responsibility |
|---|---|
| `app.py` | Application interface, visualizations, and user interactions |
| `engine.py` | Preprocessing, training, evaluation, and prediction logic |
| `tests/` | Automated machine learning engine tests |
| `.github/workflows/` | Continuous integration |
| `requirements.txt` | Dependency management |

The separation of application logic and machine learning functionality supports maintainability, testing, and future model expansion.

---

## 💻 Running Locally

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd ModelLab
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501`.

---

## 🧪 Testing and Reliability

ModelLab includes automated testing of its core machine learning engine and a GitHub Actions workflow for continuous integration.

Key methodological considerations include:

- Separation of training and evaluation data
- Training-only preprocessing
- Reproducible random seeds
- Consistent training and inference transformations
- Modular, independently testable components

---

## 🛠️ Development Roadmap

ModelLab is an actively evolving machine learning portfolio project.

### Completed

- [x] Interactive Streamlit application
- [x] Custom dataset ingestion
- [x] Exploratory data analysis
- [x] Automated preprocessing pipelines
- [x] Classification and regression models
- [x] Model performance comparison
- [x] Permutation feature importance
- [x] Batch predictions
- [x] Dynamic manual prediction interface
- [x] Automated testing and continuous integration

### Planned Enhancements

- [ ] Cross-validation and hyperparameter optimization
- [ ] Advanced classification diagnostics
- [ ] Interactive decision threshold adjustment
- [ ] SHAP-based model explanations
- [ ] Neural network integration with PyTorch
- [ ] Automated data quality and leakage warnings
- [ ] Model persistence and versioning
- [ ] Data drift detection
- [ ] LLM-assisted interpretation of model results
- [ ] Downloadable model evaluation reports

---

## ⚠️ Limitations

ModelLab is intended for exploratory machine learning, education, and model experimentation.

Model performance depends on dataset quality, feature selection, sample size, and the suitability of the selected algorithm. Feature importance should not be interpreted as evidence of causation, and classification probabilities may require calibration before use in high-stakes decisions.

---

## 👩‍💻 About the Developer

**Madeline Prestegaard**

Data Analyst | M.S. Data Science

Interested in applied machine learning, predictive analytics, natural language processing, and the development of practical, scalable data science solutions.

ModelLab is an independent portfolio project focused on transforming machine learning concepts into accessible, interactive applications.

[Connect with me on LinkedIn](https://www.linkedin.com/in/m-prestegaard/)

---

*Built with curiosity, data, and a commitment to continuous learning.*
