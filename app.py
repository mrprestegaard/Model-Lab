"""ModelLab v1.3 — Streamlit interface."""
from io import BytesIO
from hashlib import sha256
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_recall_curve, roc_curve,
)
from engine import demo, train, clean_inputs, make_models
from diagnostics import residual_summary, class_probability_summary, ols_inference

st.set_page_config(page_title="ModelLab", page_icon="🧪", layout="wide")
PURPLE, LAVENDER, PLUM, SOFT = "#7854AD", "#E6DCF6", "#30243F", "#A98AD8"
WATERMARK = "Visual created using ModelLab"

st.markdown("""
<style>
[data-testid="stTabs"] [role="tablist"] {
    display:flex !important; width:100% !important; gap:12px !important;
    padding:10px !important; background:#E6DCF6 !important;
    border-radius:12px !important; margin-top:10px !important; margin-bottom:24px !important;
    overflow-x:auto !important;
}
[data-testid="stTabs"] [role="tab"] {
    flex:1 0 auto !important; min-height:65px !important; padding:12px 20px !important;
    border-radius:8px !important; background:transparent !important; color:#30243F !important;
    justify-content:center !important; font-size:20px !important; font-weight:700 !important;
}
[data-testid="stTabs"] [role="tab"] p, [data-testid="stTabs"] [role="tab"] span {
    font-size:20px !important; font-weight:700 !important; color:inherit !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background:#7854AD !important; color:#FFFFFF !important;
}
[data-testid="stTabs"] [role="tab"]:hover:not([aria-selected="true"]) {
    background:#D5C2ED !important; color:#30243F !important;
}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {display:none !important;}
</style>
""", unsafe_allow_html=True)


def figure(title, xlabel="", ylabel="", figsize=(7, 4)):
    # Direct Figure instances avoid global pyplot figure state between sessions.
    fig = Figure(figsize=figsize, facecolor="white")
    ax = fig.subplots()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LAVENDER, alpha=.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=PLUM)
    ax.title.set_color(PLUM)
    ax.xaxis.label.set_color(PLUM)
    ax.yaxis.label.set_color(PLUM)
    return fig, ax


def show_figure(fig, key):
    fig.tight_layout(rect=(0, .065, 1, 1))
    fig.text(.98, .018, WATERMARK, ha="right", fontsize=8, color="#746981")
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", pad_inches=.16)
    data = buf.getvalue()
    st.image(data, width="stretch")
    st.download_button("Download chart (PNG)", data, file_name=f"{key}.png",
                       mime="image/png", key=f"chart_{key}", on_click="ignore")


def table(data, **kwargs):
    st.dataframe(data, **kwargs)
    st.caption(WATERMARK)


def metric_grid(items, cols=3):
    for start in range(0, len(items), cols):
        for cell, (label, value) in zip(st.columns(cols), items[start:start+cols]):
            cell.metric(label, value)
    st.caption(WATERMARK)


def fmt(x, digits=3):
    return f"{x:.{digits}f}" if np.isfinite(x) else "Unavailable"


def safe_csv(data):
    # Neutralize spreadsheet formulas in textual export cells and headers.
    def cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
            return "'" + value
        return value
    out = data.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].map(cell)
    out.columns = [cell(str(c)) for c in out.columns]
    return out.to_csv(index=False)


st.title("ModelLab | Machine Learning Studio")
st.caption("Explore data, compare models, assess statistical assumptions, and generate predictions.")
st.info("Public demonstration: upload only synthetic, public, or non-sensitive data. "
        "Uploaded data is processed in this app's hosting environment.")
with st.sidebar:
    st.header("Model configuration")
    task = st.radio("Problem type", ["Classification", "Regression"])
    upload = st.file_uploader("Upload CSV (optional)", type="csv")
    test = st.slider("Holdout fraction", .15, .40, .25, .05)
    seed = st.number_input("Random seed", 0, 99999, 42)
    use_cv = st.checkbox("Run cross-validation", value=True)
    folds = st.slider("CV folds", 2, 5, 3, disabled=not use_cv) if use_cv else 0
    st.caption("CV is performed only within training data. More folds take longer.")

try:
    if upload is not None:
        if upload.size > 10 * 1024**2:
            st.error("Training files are limited to 10 MB for this demo.")
            st.stop()
        df = pd.read_csv(upload, nrows=20001)
        source_id = sha256(upload.getvalue()).hexdigest()
    else:
        df = demo(task)
        source_id = f"demo_{task}"
except Exception as exc:
    st.error(f"Could not read CSV: {type(exc).__name__}")
    st.stop()
if len(df) > 20000 or len(df.columns) > 100:
    st.error("Demo limits: 20,000 rows and 100 columns. Please sample your data.")
    st.stop()
if df.empty or len(df.columns) < 2:
    st.error("Provide a dataset with at least two columns and multiple rows.")
    st.stop()

with st.sidebar:
    target = st.selectbox("Target", df.columns, index=len(df.columns)-1, key=f"target_{source_id}")
    options = [c for c in df if c != target]
    features = st.multiselect("Features (exclude IDs and leakage)", options,
                              default=options, key=f"features_{source_id}_{target}")
    run = st.button("Train models", type="primary", disabled=not features, width="stretch")

key = (source_id, task, target, tuple(features), test, int(seed), folds)
if run:
    st.session_state.pop("result", None)
    st.session_state.pop("importance", None)
    st.session_state.pop("manual_result", None)
    try:
        if any(df[c].nunique() > 100 for c in features if not pd.api.types.is_numeric_dtype(df[c])):
            raise ValueError("Remove categorical features with more than 100 distinct values.")
        if task == "Classification" and df[target].nunique() > 20:
            raise ValueError("Classification is limited to 20 target classes in this demo.")
        if len(features) > 50:
            raise ValueError("Select at most 50 input features.")
        with st.spinner("Training models and calculating validation scores…"):
            result = train(df, target, features, task, test, int(seed), folds, return_details=True)
            st.session_state.result = (key, result)
    except Exception as exc:
        st.error(str(exc) if isinstance(exc, ValueError) else f"Training failed: {type(exc).__name__}")

explore, evaluate, diagnostics, explain, predict = st.tabs(
    ["Explore", "Evaluate", "Diagnostics", "Explain", "Predict"]
)

with explore:
    st.header("Explore the dataset")
    metric_grid([("Rows", f"{len(df):,}"), ("Columns", len(df.columns)),
                 ("Missing cells", f"{int(df.isna().sum().sum()):,}")])
    st.subheader("Data preview")
    table(df.head(100), width="stretch")
    st.subheader("Feature profile")
    table(pd.DataFrame({"Type": df.dtypes.astype(str), "Missing %": df.isna().mean()*100,
                        "Unique": df.nunique()}))
    col = st.selectbox("Inspect distribution", df.columns, key=f"dist_{source_id}")
    if pd.api.types.is_numeric_dtype(df[col]):
        vals = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        fig, ax = figure(f"Distribution: {col}", col, "Count")
        ax.hist(vals, bins=20, color=PURPLE, edgecolor="white")
    else:
        vals = df[col].value_counts().head(20).sort_values()
        fig, ax = figure(f"Top categories: {col}", "Count", col)
        ax.barh(vals.index.astype(str), vals.values, color=PURPLE)
    show_figure(fig, "feature_distribution")

stored = st.session_state.get("result")
if not stored or stored[0] != key:
    for tab in [evaluate, diagnostics, explain, predict]:
        with tab:
            st.info("Configure and train models in the sidebar to access this section.")
    st.stop()

metrics, models, X, y, enc, detail = stored[1]
primary = detail["primary"]
model_key = "model_" + sha256(repr(key).encode()).hexdigest()[:20]
# Widget is shared across Evaluate, Diagnostics, Explain and Predict.
with evaluate:
    st.header("Evaluate predictive performance")
    st.caption("Compare algorithms on identical data splits. CV measures generalization within the training data; "
               "holdout scores are estimates on a separate partition.")
    finite_cv = metrics["CV mean"].dropna()
    metric_grid([("Models fitted", len(models)), ("CV folds", detail["folds"]),
                 (f"Highest CV {primary}", fmt(float(finite_cv.max())) if len(finite_cv) else "Unavailable")])
    st.subheader("Model leaderboard")
    table(metrics.round(4), hide_index=True, width="stretch")
    st.download_button("Export leaderboard CSV", safe_csv(metrics), "model_comparison.csv",
                       on_click="ignore")
    if detail["errors"]:
        with st.expander("Training/CV notes"):
            for name, message in detail["errors"].items():
                st.write(f"{name}: {message}")
    st.caption("Sorted by CV score (higher is better); if CV is unavailable, by holdout score. "
               "Fix model selection and tuning using training/CV; repeated holdout inspection makes it exploratory.")
    fig, ax = figure(f"Generalization comparison — {primary}", "Model", primary, (9, 4.6))
    x = np.arange(len(metrics))
    width = .24
    ax.bar(x-width, metrics["Training score"], width, label="Training", color="#D5C2ED")
    ax.bar(x, metrics["CV mean"], width, label="Cross-validation", color=SOFT)
    ax.bar(x+width, metrics[primary], width, label="Holdout", color=PURPLE)
    ax.axhline(0, color=PLUM, linewidth=.8)
    ax.set_xticks(x, metrics["Model"], rotation=25, ha="right")
    ax.legend(loc="best")
    show_figure(fig, "generalization_comparison")

    st.subheader("Inspect model")
    name = st.selectbox("Selected model (also used in Diagnostics, Explain and Predict)",
                        metrics["Model"].tolist(), key=model_key)
    model = models[name]
    p = model.predict(X)
    row = metrics.loc[metrics["Model"] == name].iloc[0]
    metric_grid([(f"Training {primary}", fmt(row["Training score"])),
                 (f"CV {primary}", fmt(row["CV mean"])),
                 (f"Holdout {primary}", fmt(row[primary])),
                 ("CV standard deviation", fmt(row["CV SD"])),
                 ("Train − CV score gap", fmt(row["Train − CV gap"])),
                 ("Fit time (seconds)", fmt(row["Fit time (s)"], 2))])
    gap = row["Train − CV gap"]
    if not np.isfinite(gap):
        st.info("CV-based overfitting assessment unavailable. Enable CV or use more training observations.")
    elif gap >= .10:
        st.warning("Potential overfitting: training score is at least 0.10 above CV score. "
                   "Investigate model complexity, data size and fold variation.")
    else:
        st.info("No large train–CV gap under the illustrative 0.10 rule. "
                "This does not prove the model generalizes or rule out underfitting.")
    st.caption("The gap is a screening heuristic, not a statistical test; training scores come from the full training fit.")
    vals = detail["fold_scores"][name]
    if len(vals):
        fig, ax = figure("Cross-validation fold scores", "Fold", primary)
        ax.bar(np.arange(1,len(vals)+1), vals, color=PURPLE)
        ax.axhline(np.mean(vals), linestyle="--", color=PLUM, label="CV mean")
        ax.set_xticks(np.arange(1,len(vals)+1)); ax.legend()
        show_figure(fig, "cv_folds")
    if enc is not None:
        labels = np.arange(len(enc.classes_))
        report = pd.DataFrame(classification_report(y, p, labels=labels,
                              target_names=enc.classes_, output_dict=True, zero_division=0)).T
        st.subheader("Holdout classification report")
        table(report.round(4))
        fig, ax = figure("Holdout confusion matrix", "Predicted class", "Actual class",
                         (max(5, min(12, len(labels)*.7)), max(4, min(12, len(labels)*.7))))
        matrix = confusion_matrix(y, p, labels=labels)
        im = ax.imshow(matrix, cmap="Purples")
        ax.grid(False)
        ax.set_xticks(labels, enc.classes_, rotation=45, ha="right")
        ax.set_yticks(labels, enc.classes_)
        if len(labels) <= 12:
            for i,j in np.ndindex(matrix.shape):
                ax.text(j,i,matrix[i,j],ha="center",va="center",
                        color="white" if matrix[i,j] > matrix.max()*.55 else PLUM, fontsize=9)
        fig.colorbar(im, ax=ax, label="Count")
        show_figure(fig, "confusion_matrix")
    else:
        metric_grid([("MAE", fmt(row["MAE"])), ("RMSE", fmt(row["RMSE"])),
                     ("Mean error (actual − predicted)", fmt(row["Mean error (actual − predicted)"]))])
        fig, ax = figure("Holdout actual vs. predicted", "Actual", "Predicted")
        ax.scatter(y, p, color=PURPLE, alpha=.6, s=18)
        lo, hi = min(np.min(y),np.min(p)), max(np.max(y),np.max(p))
        ax.plot([lo,hi], [lo,hi], "--", color=PLUM, label="Perfect prediction")
        ax.legend()
        show_figure(fig, "actual_vs_predicted")

with diagnostics:
    st.header("Statistical diagnostics")
    st.caption(f"Selected model: {name}. Explore error patterns, probability reliability and applicable statistical assumptions.")
    if enc is None:
        summary = residual_summary(y, p)
        residual = summary["residuals"]
        st.subheader("Holdout error diagnostics")
        a,b = st.columns(2)
        with a:
            fig, ax = figure("Residuals vs. fitted", "Predicted", "Actual − predicted")
            ax.scatter(p, residual, color=PURPLE, alpha=.6, s=18)
            ax.axhline(0, color=PLUM, linestyle="--")
            show_figure(fig, "residuals_vs_fitted")
            st.caption("Look for curvature, bias or changing residual spread.")
        with b:
            fig, ax = figure("Residual distribution", "Actual − predicted", "Count")
            ax.hist(residual, bins=25, color=PURPLE, edgecolor="white")
            ax.axvline(0, color=PLUM, linestyle="--")
            show_figure(fig, "residual_distribution")
            st.caption("A centered distribution suggests lower systematic error; shape alone does not establish validity.")
        fig, ax = figure("Normal Q–Q plot (holdout residuals)", "Theoretical normal quantiles", "Ordered residuals")
        (theoretical, ordered), (slope, intercept, _) = stats.probplot(residual, dist="norm")
        ax.scatter(theoretical, ordered, color=PURPLE, alpha=.65, s=16)
        ax.plot(theoretical, slope*np.asarray(theoretical)+intercept, "--", color=PLUM)
        show_figure(fig, "qq_plot")
        metric_grid([("Shapiro–Wilk W", fmt(summary["Shapiro W"])),
                     ("Shapiro p-value", fmt(summary["Shapiro p"], 5)),
                     ("Residuals tested", summary["Shapiro n"])])
        st.caption("Descriptive normality screen; small p-values indicate evidence against normality under the test assumptions. "
                   "Large p-values do not establish normality. Uses up to 5,000 randomly sampled residuals. "
                   "These are held-out prediction errors, not the fitted OLS training errors.")
        if name == "Ordinary Least Squares":
            st.subheader("Classical OLS inference — training data only")
            st.caption("Computed on the fitted, imputed and encoded training design; coefficients on numeric variables "
                       "refer to one standard-deviation change. Categorical terms are relative to the omitted reference category. "
                       "Classical standard errors presume independent, homoskedastic errors and a correctly specified model. "
                       "Inference ignores imputation and model-selection uncertainty; associations are not causal.")
            try:
                ols = ols_inference(model, detail["X_train"], detail["y_train"])
                table(ols["coefficients"], hide_index=True)
                st.download_button("Export coefficient statistics CSV", safe_csv(ols["coefficients"]),
                                   "ols_coefficients.csv", on_click="ignore")
                st.subheader("Collinearity — variance inflation factors")
                table(ols["vif"].sort_values("VIF", ascending=False).round(3), hide_index=True)
                st.caption("Larger VIF suggests greater coefficient variance from collinearity; thresholds are heuristics.")
                metric_grid([("Koenker–Breusch–Pagan LM", fmt(ols["bp_lm"])),
                             ("LM p-value", fmt(ols["bp_p"], 5)),
                             ("Residual degrees of freedom", ols["df_resid"])])
                st.caption("Screen for nonconstant residual variance in the training OLS design. "
                           "Small p-values suggest heteroscedasticity; inference may require robust standard errors.")
                fig, ax = figure("Cook's distance (training rows)", "Training row position", "Cook's distance")
                ax.scatter(np.arange(1, ols["n"]+1), ols["cook"], color=PURPLE, alpha=.7, s=15)
                ax.axhline(4/ols["n"], color=PLUM, linestyle="--", label="4/n screening rule")
                ax.legend()
                show_figure(fig, "cooks_distance")
                st.caption("High values identify potentially influential observations for further review, not automatic deletion.")
            except (ValueError, np.linalg.LinAlgError) as exc:
                st.warning(str(exc))
        else:
            st.info("Coefficient p-values, VIF, Cook's distance and the Breusch–Pagan test in ModelLab are restricted "
                    "to the OLS training design. Select Ordinary Least Squares in Evaluate for those results.")
    else:
        st.subheader("Probability reliability and discrimination (holdout)")
        label = st.selectbox("Class of interest (one vs. rest)", enc.classes_.tolist(), index=len(enc.classes_)-1)
        index = list(enc.classes_).index(label)
        prob = model.predict_proba(X)[:, index]
        try:
            s = class_probability_summary(y,prob,index)
            binary = s["binary"]
            metric_grid([("ROC-AUC", fmt(s["ROC-AUC"])), ("Average precision", fmt(s["Average precision"])),
                         ("Brier score (one vs. rest)", fmt(s["Brier score"])),
                         ("Selected class prevalence", fmt(s["base_rate"])),
                         ("Multiclass/binary log loss", fmt(row["Log loss"]))])
            left,right = st.columns(2)
            with left:
                fpr,tpr,_ = roc_curve(binary, prob)
                fig, ax = figure(f"ROC curve: {label}", "False positive rate", "True positive rate")
                ax.plot(fpr,tpr,color=PURPLE,linewidth=2)
                ax.plot([0,1],[0,1],"--",color=PLUM)
                show_figure(fig, "roc_curve")
            with right:
                precision, recall, _ = precision_recall_curve(binary,prob)
                fig, ax = figure(f"Precision–recall: {label}", "Recall", "Precision")
                ax.step(recall,precision,color=PURPLE,where="post")
                ax.axhline(s["base_rate"],linestyle="--",color=PLUM,label="Prevalence")
                ax.legend()
                show_figure(fig, "precision_recall")
            left,right = st.columns(2)
            with left:
                fig, ax = figure(f"Calibration: {label}", "Mean estimated probability", "Observed class frequency")
                ax.plot([0,1],[0,1],"--",color=PLUM,label="Ideal")
                ax.plot(s["forecast"],s["observed"],"o-",color=PURPLE,label="Quantile bins (up to 10)")
                ax.set(xlim=(0,1),ylim=(0,1)); ax.legend()
                show_figure(fig, "calibration")
            with right:
                fig, ax = figure(f"Probability distribution: {label}", "Estimated probability", "Count")
                bins=np.linspace(0,1,21)
                ax.hist(prob[binary==0],bins=bins,alpha=.65,color=SOFT,label="Other classes")
                ax.hist(prob[binary==1],bins=bins,alpha=.65,color=PURPLE,label="Selected class")
                ax.legend()
                show_figure(fig, "probability_distribution")
            st.caption("ROC-AUC measures discrimination; average precision summarizes the precision–recall curve; "
                       "Brier score and log loss measure probability error (lower is better). Calibration compares "
                       "estimated probabilities to observed frequencies; small bins are uncertain. Probabilities are not recalibrated.")
        except ValueError as exc:
            st.warning(str(exc))
        if name == "Logistic Regression":
            st.subheader("Logistic coefficients")
            estimator = model.named_steps["model"]
            # Binary logistic regression has one coefficient vector for classes_[1].
            model_classes = estimator.classes_
            columns = ([str(enc.classes_[int(model_classes[1])])] if len(model_classes)==2
                       else [str(enc.classes_[int(c)]) for c in model_classes])
            coef = pd.DataFrame(estimator.coef_.T, index=model.named_steps["prep"].get_feature_names_out(),
                                columns=columns)
            table(coef.round(5))
            st.caption("Regularized coefficients on the transformed feature scale. "
                       "Not unpenalized inference: classical p-values and intervals are not supplied.")

with explain:
    st.header("Explain model behavior")
    st.caption(f"Selected model: {name}. Permutation importance measures how the holdout score changes when a feature is shuffled.")
    importance_key = (key,name)
    if st.button("Calculate importance"):
        with st.spinner("Permuting holdout features…"):
            try:
                imp=permutation_importance(model,X,y,n_repeats=5,random_state=int(seed),
                  scoring="f1_weighted" if enc is not None else "neg_mean_absolute_error",n_jobs=1)
                st.session_state.importance=(importance_key, imp.importances_mean, imp.importances_std)
            except Exception as exc:
                st.error(f"Importance unavailable: {type(exc).__name__}")
    saved=st.session_state.get("importance")
    if saved and saved[0]==importance_key:
        imp_table=pd.DataFrame({"Feature":features,"Mean importance":saved[1],"SD":saved[2]}).sort_values("Mean importance")
        fig,ax=figure("Permutation importance", "Decrease in holdout score", "Feature",
                      (8,max(4,min(14,len(features)*.32))))
        ax.barh(imp_table.Feature,imp_table["Mean importance"],xerr=imp_table.SD,color=PURPLE,alpha=.85)
        ax.axvline(0,color=PLUM,linewidth=.8)
        show_figure(fig,"permutation_importance")
        table(imp_table.sort_values("Mean importance",ascending=False).round(5),hide_index=True)
    st.caption("Importance is predictive, not causal. Correlated features can mask each other's importance; error bars are SD across permutations.")

def predict_rows(rows):
    # Preserve numeric/categorical type from uploaded training data.
    inputs=clean_inputs(rows,features)
    for feature in features:
        if pd.api.types.is_numeric_dtype(df[feature]):
            inputs[feature]=pd.to_numeric(inputs[feature],errors="raise")
        else:
            inputs[feature]=inputs[feature].map(lambda value: str(value) if pd.notna(value) else np.nan) if pd.api.types.is_object_dtype(df[feature]) else inputs[feature]
    out=rows.copy()
    values=model.predict(inputs)
    out["prediction"]=enc.inverse_transform(values) if enc is not None else values
    if enc is not None:
        probabilities=model.predict_proba(inputs)
        for i,label in enumerate(enc.classes_):
            out[f"probability_{label}"]=probabilities[:,i]
    return out

with predict:
    st.header("Generate predictions")
    st.caption(f"Selected model: {name}")
    method=st.radio("Prediction method",["Manual input","Batch CSV"],horizontal=True)
    if method=="Manual input":
        form_key=f"manual_{model_key}"
        with st.form(form_key):
            values={}
            columns=st.columns(2)
            for i,feature in enumerate(features):
                series=df[feature]
                with columns[i%2]:
                    if pd.api.types.is_numeric_dtype(series):
                        observed=series.replace([np.inf,-np.inf],np.nan).dropna()
                        default=float(observed.median()) if not observed.empty else 0.0
                        help_text=(f"Observed range: {observed.min():g} to {observed.max():g}" if len(observed) else "No observed values.")
                        if pd.api.types.is_integer_dtype(series):
                            values[feature]=st.number_input(feature,value=int(round(default)),step=1,help=help_text,key=f"{form_key}_{i}")
                        else:
                            values[feature]=st.number_input(feature,value=default,format="%.6f",help=help_text,key=f"{form_key}_{i}")
                    else:
                        options=series.dropna().unique().tolist()
                        values[feature]=st.selectbox(feature,options,key=f"{form_key}_{i}") if options else np.nan
            submitted=st.form_submit_button("Generate prediction",type="primary")
        if submitted:
            try:
                st.session_state.manual_result=((key,name),predict_rows(pd.DataFrame([values],columns=features)))
            except Exception as exc:
                st.session_state.pop("manual_result",None)
                st.error(f"Prediction failed: {type(exc).__name__}")
        previous=st.session_state.get("manual_result")
        if previous and previous[0]==(key,name):
            out=previous[1]
            result=out["prediction"].iloc[0]
            st.metric("Predicted outcome",str(result) if enc is not None else fmt(result,4))
            st.caption(WATERMARK)
            if enc is not None:
                fig,ax=figure("Estimated class probabilities","Class","Probability")
                ax.bar(enc.classes_,[out[f"probability_{c}"].iloc[0] for c in enc.classes_],color=PURPLE)
                ax.set_ylim(0,1); ax.tick_params(axis="x",rotation=25)
                show_figure(fig,"manual_probabilities")
            table(out,hide_index=True)
            st.download_button("Export prediction",safe_csv(out),"manual_prediction.csv",on_click="ignore")
    else:
        st.download_button("Download input template",safe_csv(df[features].head(5)),"template.csv",on_click="ignore")
        new=st.file_uploader("Prediction CSV",type="csv",key="prediction")
        if new is not None:
            try:
                if new.size>10*1024**2:
                    raise ValueError("Prediction file is limited to 10 MB.")
                rows=pd.read_csv(new,nrows=10001)
                if len(rows)>10000 or len(rows.columns)>100:
                    raise ValueError("Batch prediction is limited to 10,000 rows and 100 columns.")
                missing=[f for f in features if f not in rows]
                if missing:
                    st.error("Missing required features: "+", ".join(missing))
                elif rows.empty:
                    st.error("Prediction file is empty.")
                else:
                    out=predict_rows(rows)
                    table(out)
                    st.download_button("Export predictions",safe_csv(out),"predictions.csv",on_click="ignore")
            except Exception as exc:
                st.error(str(exc) if isinstance(exc,ValueError) else f"Prediction failed: {type(exc).__name__}")
