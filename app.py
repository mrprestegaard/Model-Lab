"""ModelLab v1.7 — Workspace navigation."""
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
from performance import (MAX_ROWS, MAX_UPLOAD_MB, MAX_FEATURES, MAX_CATEGORIES,
                         MAX_PREDICTION_ROWS, BATCH_ROWS, MODE_LIMITS, read_csv_bounded,
                         profile_dataset, plot_positions, sample_positions, predict_in_batches)
from threadpoolctl import threadpool_limits
from diagnostics import residual_summary, class_probability_summary, ols_inference
from neural_ui import render_nn, clear_nn
from feature_engineering import required_inputs, is_numeric, validate_selection
from feature_ui import render_studio, clear_recipe, manual_raw_values

st.set_page_config(page_title="ModelLab", page_icon="🧪", layout="wide")
PURPLE, LAVENDER, PLUM, SOFT = "#7854AD", "#E6DCF6", "#30243F", "#A98AD8"
WATERMARK = "Visual created using ModelLab"

st.markdown("""
<style>
[data-testid="stSidebar"] { background:#17131C; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#E6DCF6; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color:#FFFFFF; }
[data-testid="stSidebar"] [data-testid="stButton"] button {
    justify-content:flex-start; text-align:left; min-height:42px;
    border-radius:8px; padding:8px 14px; font-weight:600;
}
[data-testid="stSidebar"] button[kind="secondary"] {
    color:#E6DCF6; background:transparent; border:1px solid transparent;
}
[data-testid="stSidebar"] button[kind="secondary"]:hover:not(:disabled) {
    background:#30243F; border-color:#7854AD; color:white;
}
[data-testid="stSidebar"] button[kind="primary"] {
    color:#FFFFFF; background:#7854AD; border-color:#7854AD;
}
[data-testid="stSidebar"] button:disabled { opacity:.45; }
[data-testid="stSidebar"] button[kind="primary"] p { color:white; }
[data-testid="stExpander"] summary { border-radius:8px; }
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
    fig.clear()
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


def safe_csv(data, header=True):
    # Neutralize spreadsheet formulas in textual export cells and headers.
    def cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
            return "'" + value
        return value
    out = data.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].map(cell)
    out.columns = [cell(str(c)) for c in out.columns]
    return out.to_csv(index=False,header=header)


# Data, applied configuration, and model results are non-widget session state.
# Moving between workspaces therefore does not discard a dataset or retrain models.
NAVIGATION = {
    "DATA": ("Home", "Explore", "Feature Engineering"),
    "MODELING": ("Train Models", "Neural Networks"),
    "ANALYSIS": ("Evaluate", "Diagnostics", "Explain"),
    "OUTPUT": ("Predict",),
}


def clear_results():
    for k in ("result", "importance", "manual_result", "diag_requested", "diag_cache",
              "batch_result", "chosen_model", "model_selected", "model_context", "diag_label", "prediction_method_choice"):
        st.session_state.pop(k, None)


def clear_dataset():
    for k in ("dataset", "dataset_profile", "dataset_config", "dataset_name",
              "distribution_cache", "training_settings", "nn_config_draft", "applied_recipe", "nn_method_choice"):
        st.session_state.pop(k, None)
    clear_results()
    clear_nn()
    clear_recipe()


def session_compute(key, fn):
    """One active model's diagnostics; never place uploaded data in a shared cache."""
    cache = st.session_state.setdefault("diag_cache", {})
    if key not in cache:
        cache[key] = fn()
    return cache[key]


def navigate(page):
    st.session_state.workspace_page = page


def active_recipe(target):
    return tuple(r for r in st.session_state.get("feature_rules", ()) if target not in r.sources)


def feature_options(df, target, recipe):
    return [c for c in df if c != target] + [r.name for r in recipe]


def default_features(df, profile, target, recipe=()):
    # Work with wide datasets without exceeding the engine's selection cap.
    return ([c for c in df if c != target and
             (is_numeric(df[c]) or profile.loc[c, "Unique"] <= MAX_CATEGORIES)]
            + [r.name for r in recipe])[:MAX_FEATURES]


def config_revision():
    st.session_state.config_revision = st.session_state.get("config_revision", 0) + 1


def install_dataset(df, source_id, name, task):
    # Parse and profile before discarding the previous session (failed loads are safe).
    info = profile_dataset(df)
    target = df.columns[-1]
    config = (task, target, tuple(default_features(df, info[0], target)), .20, 52)
    clear_dataset()
    st.session_state.dataset = (source_id, df)
    st.session_state.dataset_profile = info
    st.session_state.dataset_name = name
    st.session_state.dataset_config = config
    st.session_state.applied_recipe = ()
    config_revision()
    navigate("Explore")
    st.rerun()


st.session_state.setdefault("workspace_page", "Home")
# Clear any legacy v1.6 session layout if a running browser survives a code reload.
if st.session_state.get("dataset") is not None and (
    len(st.session_state.dataset) != 2 or "dataset_config" not in st.session_state
):
    clear_dataset()
ready = st.session_state.get("dataset") is not None
if not ready:
    navigate("Home")
page = st.session_state.workspace_page
with st.sidebar:
    st.header("🧪 ModelLab")
    st.caption("Machine Learning Studio")
    for group, pages in NAVIGATION.items():
        st.caption(group)
        for destination in pages:
            st.button(destination, key=f"nav_{destination}",
                      type="primary" if destination == page else "secondary",
                      width="stretch", disabled=(not ready and destination != "Home"),
                      on_click=navigate, args=(destination,))
    st.divider()
    if ready:
        st.caption("Dataset loaded for this session")
    else:
        st.caption("Choose a dataset on Home to begin.")

if page == "Home":
    st.title("Welcome to ModelLab")
    st.caption("Your interactive machine learning workspace.")
    if ready:
        with st.container(border=True):
            st.subheader("Continue your session")
            st.text(st.session_state.dataset_name)
            st.caption(f"{len(st.session_state.dataset[1]):,} rows · {len(st.session_state.dataset[1].columns)} columns")
            st.button("Resume workspace", type="primary", on_click=navigate, args=("Explore",))
            st.caption("Loading a different dataset below will replace this session, including its trained models and feature recipe.")
    st.subheader("Start with a dataset")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Use a sample dataset")
            st.caption("Explore a built-in example without uploading a file.")
            samples = {"Breast cancer — classification": "Classification",
                       "Diabetes — regression": "Regression"}
            sample = st.radio("Sample dataset", list(samples), key="home_sample")
            st.caption("Educational examples only; not for clinical decisions.")
            if st.button("Load sample dataset", type="primary", width="stretch"):
                try:
                    task = samples[sample]
                    install_dataset(demo(task), f"demo_{task}", sample, task)
                except Exception as exc:
                    st.error(f"Could not load sample: {type(exc).__name__}")
    with right:
        with st.container(border=True):
            st.subheader("Upload your own data")
            st.caption(f"CSV · up to {MAX_ROWS:,} rows · {MAX_UPLOAD_MB} MB")
            upload = st.file_uploader("Training dataset", type="csv", key="home_upload")
            upload_task = st.radio("Problem type", ["Classification", "Regression"], key="home_task",
                                   horizontal=True, help="Classification predicts a category; regression predicts a quantity.")
            if st.button("Load uploaded dataset", type="primary", disabled=upload is None, width="stretch"):
                try:
                    with st.spinner("Reading and profiling dataset…"):
                        incoming = read_csv_bounded(upload)
                        source_id = sha256(upload.getbuffer()).hexdigest()
                        install_dataset(incoming, source_id, upload.name, upload_task)
                except Exception as exc:
                    st.error(str(exc) if isinstance(exc, ValueError) else f"Could not read CSV: {type(exc).__name__}")
    st.info("Public demonstration: upload only synthetic, public, or non-sensitive data. "
            "Uploads are processed in this app's hosting environment.")
    st.caption("After loading, confirm the target and input features before training. Nothing trains automatically.")
    st.stop()

source_id, df = st.session_state.dataset
profile, missing_cells, frame_mb = st.session_state.dataset_profile
task, target, features, test, seed = st.session_state.dataset_config
recipe = active_recipe(target)

# A recipe edit is intentional: synchronize selected features and invalidate stale fits.
pending = st.session_state.pop("pending_feature", None)
if recipe != st.session_state.get("applied_recipe", ()):
    allowed = feature_options(df, target, recipe)
    features = tuple(c for c in features if c in allowed)
    if pending in allowed and pending not in features and len(features) < MAX_FEATURES:
        features += (pending,)
    st.session_state.dataset_config = (task, target, features, test, seed)
    st.session_state.applied_recipe = recipe
    clear_results()
    clear_nn()
    config_revision()
    st.info("Feature recipe updated. Retrain models to use the current recipe.")

# Top-of-page dataset context, available in every analytical workspace.
st.text(st.session_state.dataset_name)
st.caption(f"{len(df):,} rows · {len(df.columns)} original columns · {task} · Target: {target} · "
           f"{len(features)} selected features · {test:.0%} holdout · Seed {seed}")
config_prefix = f"cfg_{st.session_state.config_revision}"
with st.expander("Dataset configuration", expanded=(page == "Explore")):
    st.caption("Edit the shared configuration here. Changes only take effect when you apply them; applying a change clears any trained models.")
    col1, col2, col3 = st.columns(3)
    with col1:
        draft_task = st.radio("Problem type", ["Classification", "Regression"],
                              index=["Classification", "Regression"].index(task), key=f"{config_prefix}_task")
    with col2:
        draft_target = st.selectbox("Target (outcome to predict)", list(df.columns),
                                    index=list(df.columns).index(target), key=f"{config_prefix}_target")
    with col3:
        draft_test = st.slider("Holdout fraction", .15, .40, test, .05, key=f"{config_prefix}_test")
        draft_seed = st.number_input("Random seed", 0, 99999, int(seed), key=f"{config_prefix}_seed")
    draft_recipe = active_recipe(draft_target)
    options = feature_options(df, draft_target, draft_recipe)
    defaults = list(features) if draft_target == target else default_features(df, profile, draft_target, draft_recipe)
    # When returning to a workspace, widget cleanup cannot change the applied selection.
    draft_features = st.multiselect("Features (exclude IDs and leakage)", options,
                      default=[c for c in defaults if c in options],
                      key=f"{config_prefix}_features_{draft_target}")
    st.caption(f"{len(draft_features)} selected · up to {MAX_FEATURES} allowed · {len(draft_recipe)} available feature rules")
    if any(c in df and not is_numeric(df[c]) and profile.loc[c, "Unique"] > MAX_CATEGORIES for c in draft_features):
        st.warning("A high-cardinality text feature is selected. Engineer a grouped or extracted feature, then deselect the original if needed.")
    draft = (draft_task, draft_target, tuple(draft_features), draft_test, int(draft_seed))
    changed = draft != st.session_state.dataset_config
    if changed:
        st.warning("Unapplied changes. Workspaces still use the configuration shown above.")
    apply, reset = st.columns(2)
    with apply:
        if st.button("Apply configuration", type="primary", disabled=not changed, width="stretch"):
            try:
                validate_selection(df, draft_target, draft_features, draft_recipe)
                st.session_state.dataset_config = draft
                st.session_state.applied_recipe = draft_recipe
                st.session_state.pop("training_settings", None)
                st.session_state.pop("feature_preview", None)
                clear_results()
                clear_nn()
                config_revision()
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    with reset:
        if st.button("Discard unapplied changes", disabled=not changed, width="stretch"):
            config_revision()
            st.rerun()
if changed:
    st.warning("Dataset configuration has unapplied edits. Apply or discard them above before training or engineering features.")

features = list(features)
raw_features = required_inputs(features, recipe)
nn_context = (source_id, task, target, tuple(features), test, int(seed), recipe)
nn_saved = st.session_state.get("nn_result")
if nn_saved and nn_saved[0] != nn_context:
    clear_nn()
stored = st.session_state.get("result")
if stored and stored[0][:7] != nn_context:
    clear_results()
    stored = None

if page == "Feature Engineering":
    if not changed:
        render_studio(df, target, task, test, int(seed), source_id, table, safe_csv)
    st.stop()

if page == "Neural Networks":
    if not changed:
        render_nn(df, target, features, task, test, int(seed), nn_context, stored,
                  figure, show_figure, table, metric_grid, safe_csv, feature_rules=recipe)
    st.stop()

if page == "Train Models":
    st.header("Train models")
    st.caption("Select algorithms and the amount of computation. All models use the applied dataset configuration.")
    available = list(make_models(task, int(seed)))
    defaults = (["Dummy (prior)", "Logistic Regression", "Histogram Gradient Boosting"]
                if task == "Classification" else ["Dummy (mean)", "Ridge Regression", "Histogram Gradient Boosting"])
    previous_settings = st.session_state.get("training_settings", ("Balanced", False, 3, defaults))
    col1, col2 = st.columns(2)
    with col1:
        selected = st.multiselect("Models to train", available,
                                  default=[m for m in previous_settings[3] if m in available], key=f"train_models_{task}")
        mode = st.radio("Training mode", list(MODE_LIMITS), index=list(MODE_LIMITS).index(previous_settings[0]),
                        help="Only training rows are sampled. The holdout stays fixed.", key="train_mode")
    with col2:
        use_cv = st.checkbox("Run cross-validation", value=previous_settings[1],
                             help="Each fold adds another model fit. Enable only when needed.", key="train_cv")
        fold_setting = st.slider("CV folds", 2, 5, previous_settings[2], disabled=not use_cv, key="train_folds")
    st.session_state.training_settings = (mode, use_cv, fold_setting, list(selected))
    folds = fold_setting if use_cv else 0
    cap = MODE_LIMITS[mode]
    st.caption(f"{len(selected)*(1+folds)} planned model fits. Actual CV folds may be reduced for small datasets.")
    if cap is None:
        st.warning("Full Dataset uses all eligible training rows and may exceed free hosting resources.")
    else:
        st.caption(f"Up to {cap:,} training rows; full holdout used for metrics.")
    training_key = nn_context + (folds, mode, tuple(selected))
    col1, col2 = st.columns(2)
    with col1:
        run = st.button("Train selected models", type="primary", disabled=changed or not features or not selected, width="stretch")
    with col2:
        if st.button("Clear traditional models / free memory", width="stretch"):
            clear_results()
    if run:
        clear_results()
        try:
            if task == "Classification" and profile.loc[target, "Unique"] > 20:
                raise ValueError("Classification is limited to 20 target classes.")
            validate_selection(df, target, features, recipe)
            with st.spinner("Training selected models and calculating validation scores…"):
                result = train(df, target, features, task, test, int(seed), folds, return_details=True,
                               selected_models=selected, max_train_rows=cap, feature_rules=recipe)
                if "Ordinary Least Squares" not in result[1]:
                    result[5].pop("X_train", None)
                    result[5].pop("y_train", None)
                st.session_state.result = (training_key, result)
        except Exception as exc:
            st.error(str(exc) if isinstance(exc, ValueError) else f"Training failed: {type(exc).__name__}")
    fitted = st.session_state.get("result")
    if fitted:
        st.success(f"{len(fitted[1][1])} models trained and ready to evaluate.")
        if fitted[0] != training_key:
            st.info("Training settings have changed. Existing results remain available until you train again.")
        st.button("Continue to Evaluate", type="primary", on_click=navigate, args=("Evaluate",))
    else:
        st.info("Click Train selected models to begin. No model fits run just from navigating between pages.")
    st.stop()

if page == "Explore":
    with st.container():
        st.header("Explore the dataset")
        metric_grid([("Rows", f"{len(df):,}"), ("Columns", len(df.columns)),
                     ("Missing cells", f"{missing_cells:,}"), ("Parsed memory", f"{frame_mb:.1f} MiB")])
        st.subheader("Data preview")
        table(df.head(100), width="stretch")
        st.subheader("Feature profile")
        table(profile)
        col = st.selectbox("Inspect distribution", df.columns, key=f"dist_{source_id}")
        dist_key=(source_id,col)
        cached=st.session_state.get("distribution_cache")
        if not cached or cached[0]!=dist_key:
            if pd.api.types.is_numeric_dtype(df[col]):
                vals=df[col].replace([np.inf,-np.inf],np.nan).dropna()
                counts,edges=np.histogram(vals,bins=20)
                cached=(dist_key,"numeric",counts,edges)
            else:
                counts=df[col].value_counts().head(20).sort_values()
                cached=(dist_key,"categorical",counts)
            st.session_state.distribution_cache=cached
        if cached[1]=="numeric":
            counts,edges=cached[2:]
            fig,ax=figure(f"Distribution: {col}",col,"Count")
            ax.bar(edges[:-1],counts,width=np.diff(edges),align="edge",color=PURPLE,edgecolor="white")
        else:
            vals=cached[2]
            fig,ax=figure(f"Top categories: {col}","Count",col)
            ax.barh(vals.index.astype(str),vals.values,color=PURPLE)
        show_figure(fig, "feature_distribution")

    st.stop()

stored = st.session_state.get("result")
if not stored or stored[0][:7] != nn_context:
    st.header(page)
    st.info("Train traditional models first to access this workspace. Neural networks train independently.")
    st.button("Go to Train Models", type="primary", on_click=navigate, args=("Train Models",))
    st.stop()

key = stored[0]
metrics, models, X, y, enc, detail = stored[1]
primary = detail["primary"]
model_key = "model_" + sha256(repr(key).encode()).hexdigest()[:20]
model_names = metrics["Model"].tolist()
chosen = st.session_state.get("chosen_model", model_names[0])
if chosen not in model_names:
    chosen = model_names[0]
name = st.selectbox("Inspect model / prediction model", model_names,
                    index=model_names.index(chosen), key="model_selected")
st.session_state.chosen_model = name
model=models[name]
p=detail["holdout_predictions"][name]
row=metrics.loc[metrics["Model"]==name].iloc[0]
# Bound diagnostics and prediction state to one active model.
context=(key,name)
if st.session_state.get("model_context")!=context:
    for k in ("diag_requested","diag_cache","importance","manual_result","batch_result","diag_label","prediction_method_choice","diag_class_widget","prediction_method_widget"):
        st.session_state.pop(k,None)
    st.session_state.model_context=context

if page == "Evaluate":
    with st.container():
        st.header("Evaluate predictive performance")
        st.caption("Compare algorithms on identical data splits. CV measures generalization within the training data; "
                   "holdout scores are estimates on a separate partition.")
        finite_cv = metrics["CV mean"].dropna()
        metric_grid([("Models fitted", len(models)), ("CV folds", detail["folds"]),
                     (f"Highest CV {primary}", fmt(float(finite_cv.max())) if len(finite_cv) else "Unavailable")])
        metric_grid([("Training rows used",f'{detail["training_rows"]:,}'),("Available training rows",f'{detail["available_train_rows"]:,}'),("Full holdout rows",f'{detail["holdout_rows"]:,}')])
        st.subheader("Model leaderboard")
        table(metrics.round(4), hide_index=True, width="stretch")
        st.download_button("Export leaderboard CSV", safe_csv(metrics), "model_comparison.csv",
                           on_click="ignore")
        if detail["errors"]:
            with st.expander("Training/CV notes"):
                for failed_name, message in detail["errors"].items():
                    st.write(f"{failed_name}: {message}")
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
        st.caption(f"Selected model: {name}. Change it using the model selector above.")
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
            ix=plot_positions(len(y),seed=int(seed))
            ax.scatter(np.asarray(y)[ix],p[ix],color=PURPLE,alpha=.6,s=18)
            lo, hi = min(np.min(y),np.min(p)), max(np.max(y),np.max(p))
            ax.plot([lo,hi], [lo,hi], "--", color=PLUM, label="Perfect prediction")
            ax.legend()
            show_figure(fig, "actual_vs_predicted")
            st.caption(f"Visual shows {len(ix):,} of {len(y):,} holdout observations; metrics use the full holdout.")

if page == "Diagnostics":
    with st.container():
        st.header("Statistical diagnostics")
        st.caption(f"Selected model: {name}. Explore error patterns, probability reliability and applicable statistical assumptions.")
        # The class selector is outside the expensive section, so changing it never auto-runs diagnostics.
        label=None
        if enc is not None:
            classes=enc.classes_.tolist()
            preferred=st.session_state.get("diag_label",classes[-1])
            label=st.selectbox("Class of interest (one vs. rest)",classes,index=classes.index(preferred) if preferred in classes else len(classes)-1,key="diag_class_widget")
            st.session_state.diag_label=label
        diag_key=(context,label)
        if st.button("Calculate statistical diagnostics",type="primary"):
            st.session_state.diag_requested=diag_key
            st.session_state.diag_cache={}
        if st.session_state.get("diag_requested")!=diag_key:
            st.info("Click Calculate statistical diagnostics to run model-specific tests and plots.")
            st.stop()
        if enc is None:
            summary = session_compute("residual_summary",lambda:residual_summary(y,p))
            residual = summary["residuals"]
            st.subheader("Holdout error diagnostics")
            a,b = st.columns(2)
            with a:
                fig, ax = figure("Residuals vs. fitted", "Predicted", "Actual − predicted")
                ix=plot_positions(len(y),seed=int(seed))
                ax.scatter(p[ix],residual[ix],color=PURPLE,alpha=.6,s=18)
                ax.axhline(0, color=PLUM, linestyle="--")
                show_figure(fig, "residuals_vs_fitted")
                st.caption(f"Shown: {len(ix):,} holdout rows. Look for curvature, bias or changing residual spread.")
            with b:
                fig, ax = figure("Residual distribution", "Actual − predicted", "Count")
                ax.hist(residual, bins=25, color=PURPLE, edgecolor="white")
                ax.axvline(0, color=PLUM, linestyle="--")
                show_figure(fig, "residual_distribution")
                st.caption("A centered distribution suggests lower systematic error; shape alone does not establish validity.")
            fig, ax = figure("Normal Q–Q plot (holdout residuals)", "Theoretical normal quantiles", "Ordered residuals")
            ix=plot_positions(len(residual),seed=int(seed))
            (theoretical, ordered), (slope, intercept, _) = session_compute("qq",lambda:stats.probplot(residual[ix],dist="norm"))
            ax.scatter(theoretical, ordered, color=PURPLE, alpha=.65, s=16)
            ax.plot(theoretical, slope*np.asarray(theoretical)+intercept, "--", color=PLUM)
            show_figure(fig, "qq_plot")
            st.caption(f"Q–Q plot includes {len(ix):,} reproducibly sampled holdout errors.")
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
                    with threadpool_limits(limits=1):
                        ols = session_compute("ols",lambda:ols_inference(model,detail["X_train"],detail["y_train"]))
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
                    ix=plot_positions(ols["n"],seed=int(seed))
                    # Preserve the largest influential values even when plotting a sample.
                    top=np.argsort(np.nan_to_num(ols["cook"],nan=-1))[-min(50,ols["n"]):]
                    ix=np.union1d(ix,top)
                    ax.scatter(ix+1,ols["cook"][ix],color=PURPLE,alpha=.7,s=15)
                    ax.axhline(4/ols["n"], color=PLUM, linestyle="--", label="4/n screening rule")
                    ax.legend()
                    show_figure(fig, "cooks_distance")
                    st.caption("Sampled plot includes the largest Cook’s distances; high values warrant review, not automatic deletion.")
                except (ValueError, np.linalg.LinAlgError) as exc:
                    st.warning(str(exc))
            else:
                st.info("Coefficient p-values, VIF, Cook's distance and the Breusch–Pagan test in ModelLab are restricted "
                        "to the OLS training design. Select Ordinary Least Squares in the model selector above for those results.")
        else:
            st.subheader("Probability reliability and discrimination (holdout)")
            index = list(enc.classes_).index(label)
            with threadpool_limits(limits=1):
                prob=session_compute("prob",lambda:predict_in_batches(model,X,probability=True)[:,index].copy())
            try:
                s = session_compute("class_summary",lambda:class_probability_summary(y,prob,index))
                binary = s["binary"]
                metric_grid([("ROC-AUC", fmt(s["ROC-AUC"])), ("Average precision", fmt(s["Average precision"])),
                             ("Brier score (one vs. rest)", fmt(s["Brier score"])),
                             ("Selected class prevalence", fmt(s["base_rate"])),
                             ("Multiclass/binary log loss", fmt(row["Log loss"]))])
                left,right = st.columns(2)
                with left:
                    fpr,tpr,_=session_compute("roc",lambda:roc_curve(binary,prob))
                    fig, ax = figure(f"ROC curve: {label}", "False positive rate", "True positive rate")
                    curve_ix=np.unique(np.linspace(0,len(fpr)-1,min(5000,len(fpr)),dtype=int))
                    ax.plot(fpr[curve_ix],tpr[curve_ix],color=PURPLE,linewidth=2)
                    ax.plot([0,1],[0,1],"--",color=PLUM)
                    show_figure(fig, "roc_curve")
                with right:
                    precision,recall,_=session_compute("pr",lambda:precision_recall_curve(binary,prob))
                    fig, ax = figure(f"Precision–recall: {label}", "Recall", "Precision")
                    curve_ix=np.unique(np.linspace(0,len(recall)-1,min(5000,len(recall)),dtype=int))
                    ax.step(recall[curve_ix],precision[curve_ix],color=PURPLE,where="post")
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

if page == "Explain":
    with st.container():
        st.header("Explain model behavior")
        st.caption(f"Selected model: {name}. Permutation importance shuffles original inputs and then reapplies all engineered transformations that depend on them.")
        importance_key = (key,name)
        if st.button("Calculate importance"):
            with st.spinner("Permuting holdout features…"):
                try:
                    ix=sample_positions(np.asarray(y),5000,int(seed),enc is not None)
                    with threadpool_limits(limits=1):
                        imp=permutation_importance(model,X.iloc[ix],np.asarray(y)[ix],n_repeats=3,random_state=int(seed),
                          scoring="f1_weighted" if enc is not None else "neg_mean_absolute_error",n_jobs=1)
                    st.session_state.importance=(importance_key,imp.importances_mean,imp.importances_std,len(ix))
                except Exception as exc:
                    st.error(f"Importance unavailable: {type(exc).__name__}")
        saved=st.session_state.get("importance")
        if saved and saved[0]==importance_key:
            imp_table=pd.DataFrame({"Feature":list(X.columns),"Mean importance":saved[1],"SD":saved[2]}).sort_values("Mean importance")
            fig,ax=figure("Permutation importance", "Decrease in holdout score", "Feature",
                          (8,max(4,min(14,len(X.columns)*.32))))
            ax.barh(imp_table.Feature,imp_table["Mean importance"],xerr=imp_table.SD,color=PURPLE,alpha=.85)
            ax.axvline(0,color=PLUM,linewidth=.8)
            show_figure(fig,"permutation_importance")
            table(imp_table.sort_values("Mean importance",ascending=False).round(5),hide_index=True)
            st.caption(f"Importance calculated using {saved[3]:,} holdout rows and three permutations per feature.")
        st.caption("Importance is predictive, not causal. Correlated features can mask each other's importance; error bars are SD across permutations.")

def predict_rows(rows):
    # Fitted feature engineering receives original fields, not manually engineered data.
    inputs=rows[list(raw_features)]
    reserved=["prediction"]+([f"probability_{c}" for c in enc.classes_] if enc is not None else [])
    if any(c in rows for c in reserved):
        raise ValueError("Remove pre-existing prediction/probability output columns before scoring.")
    out=rows.copy()
    fe=model.named_steps["features"]
    engineered=fe.transform(inputs)
    for rule in fe.active_rules_:
        out[rule.name]=engineered[rule.name]
    with threadpool_limits(limits=1):
        values=predict_in_batches(model,inputs)
    out["prediction"]=enc.inverse_transform(values) if enc is not None else values
    if enc is not None:
        with threadpool_limits(limits=1):
            probabilities=predict_in_batches(model,inputs,probability=True)
        for i,label in enumerate(enc.classes_):
            out[f"probability_{label}"]=probabilities[:,i]
    return out

if page == "Predict":
    with st.container():
        st.header("Generate predictions")
        st.caption(f"Selected model: {name}")
        st.info("Supply original input fields only. The fitted recipe automatically rebuilds engineered features, and the output includes their recomputed values.")
        st.caption("Required original fields: "+", ".join(raw_features))
        fitted_recipe=model.named_steps["features"].describe()
        if len(fitted_recipe):
            with st.expander("Fitted feature transformations"):
                table(fitted_recipe,hide_index=True)
        methods=["Manual input","Batch CSV"]
        method=st.radio("Prediction method",methods,index=methods.index(st.session_state.get("prediction_method_choice","Manual input")),horizontal=True,key="prediction_method_widget")
        st.session_state.prediction_method_choice=method
        if method=="Manual input":
            form_key=f"manual_{model_key}"
            with st.form(form_key):
                values=manual_raw_values(df,raw_features,form_key)
                submitted=st.form_submit_button("Generate prediction",type="primary")
            if submitted:
                try:
                    st.session_state.manual_result=((key,name),predict_rows(pd.DataFrame([values],columns=raw_features)))
                except Exception as exc:
                    st.session_state.pop("manual_result",None)
                    st.error(str(exc) if isinstance(exc,ValueError) else f"Prediction failed: {type(exc).__name__}")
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
            st.download_button("Download input template",safe_csv(df[list(raw_features)].head(5)),"template.csv",on_click="ignore")
            def reset_batch():
                st.session_state.pop("batch_result",None)
            new=st.file_uploader("Prediction CSV",type="csv",key="prediction",on_change=reset_batch)
            if new is not None and st.button("Generate batch predictions",type="primary"):
                reset_batch()
                try:
                    rows=read_csv_bounded(new,max_rows=MAX_PREDICTION_ROWS,min_columns=1)
                    missing=[f for f in raw_features if f not in rows]
                    if missing:
                        raise ValueError("Missing required original fields: "+", ".join(missing))
                    # Process bounded chunks and hold only a small preview + downloadable CSV.
                    buf=BytesIO()
                    preview=None
                    with st.spinner("Generating predictions in batches…"):
                        for offset in range(0,len(rows),BATCH_ROWS):
                            out=predict_rows(rows.iloc[offset:offset+BATCH_ROWS])
                            if preview is None:
                                preview=out.head(100).copy()
                            csv=safe_csv(out,header=(offset==0))
                            buf.write(csv.encode("utf-8"))
                            if buf.tell()>60*1024**2:
                                raise ValueError("Prediction export exceeds 60 MiB. Split the input into smaller files.")
                        st.session_state.batch_result=(context,preview,buf.getvalue(),len(rows))
                except Exception as exc:
                    st.error(str(exc) if isinstance(exc,ValueError) else f"Prediction failed: {type(exc).__name__}")
            batch=st.session_state.get("batch_result")
            if batch and batch[0]==context:
                st.success(f"Generated {batch[3]:,} predictions.")
                st.caption("Preview of the first 100 rows; the CSV contains every prediction.")
                table(batch[1],hide_index=True)
                st.download_button("Export predictions",batch[2],"predictions.csv",on_click="ignore")
