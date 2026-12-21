"""On-demand feature recipe editor and training-only preview."""
import json
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from feature_engineering import (Rule, FeatureEngineer, validate_rules, validate_selection,
                                 is_numeric, required_inputs, MAX_RULES)
from performance import sample_positions

OPERATIONS={
    "Custom numeric buckets":"custom_bins",
    "Equal-width numeric buckets":"equal_bins",
    "Quantile-based numeric buckets":"quantile_bins",
    "Extract first letters (e.g. Cabin deck)":"letters",
    "Extract first number (e.g. Cabin number)":"number",
    "Split text by delimiter":"split",
    "Extract text between delimiters":"between",
    "Group rare or unseen categories":"rare",
    "Missing-value indicator":"missing",
    "Text length":"length",
    "Add two numeric fields (optional offset)":"sum",
    "Divide two numeric fields":"ratio",
    "Log(1 + value)":"log1p",
    "Conditional numeric flag":"flag",
}
NUMERIC_KINDS={"custom_bins","equal_bins","quantile_bins","sum","ratio","log1p","flag"}

def clear_recipe():
    for k in ("feature_rules","feature_preview","pending_feature"):
        st.session_state.pop(k,None)

def render_studio(df,target,task,test,seed,source_id,table,safe_csv):
    st.header("Feature Engineering Studio")
    st.caption("Create model-ready features from original dataset columns. Recipes are fitted on training data and automatically replayed for prediction.")
    st.info("Create features here, then manage your selected inputs in Dataset configuration above. New features are selected automatically when space is available. For high-cardinality fields such as Cabin or Name, deselect the original field if you only want the engineered version. No models train here.")
    all_rules=list(st.session_state.get("feature_rules",()))
    st.subheader("Create a feature")
    op=st.selectbox("Transformation",list(OPERATIONS),key="fe_operation")
    kind=OPERATIONS[op]
    sources=[c for c in df if c!=target and (kind not in NUMERIC_KINDS or is_numeric(df[c]))]
    if not sources:
        st.warning("No eligible original columns for this operation.")
    else:
        src=st.selectbox("Original input column",sources,key=f"fe_source_{kind}_{source_id}_{target}")
        other=None
        if kind in ("sum","ratio"):
            other=st.selectbox("Second numeric column",sources,index=min(1,len(sources)-1),key=f"fe_second_{kind}_{source_id}_{target}")
        suffix={"custom_bins":"Bucket","equal_bins":"Bucket","quantile_bins":"Bucket","letters":"Letters","number":"Number","split":"Part","between":"Extracted","rare":"Grouped","missing":"Missing","length":"Length","sum":"Sum","ratio":"Ratio","log1p":"Log","flag":"Flag"}[kind]
        feature_name=st.text_input("New feature name",value=f"{src}_{suffix}",key=f"fe_name_{kind}_{src}_{source_id}")
        params=()
        invalid=None
        if kind=="custom_bins":
            boundaries=st.text_input("Bucket boundaries (comma-separated)",value="10, 30, 100",key="fe_boundaries")
            labels=st.text_input("Bucket labels (optional, comma-separated)",value="",key="fe_labels",help="Provide one more label than boundary. Leave empty for Bucket 1, Bucket 2, …")
            st.caption("Intervals are lower-inclusive and upper-exclusive. The first/last bucket extends to −∞/+∞; missing values stay missing.")
            try:
                edges=tuple(float(x.strip()) for x in boundaries.split(","))
                names=tuple(x.strip() for x in labels.split(",")) if labels.strip() else tuple(f"Bucket {i+1}" for i in range(len(edges)+1))
                params=(edges,names)
            except ValueError:
                invalid="Enter numeric boundaries separated by commas."
        elif kind in ("equal_bins","quantile_bins"):
            params=(st.slider("Number of buckets",2,20,4,key=f"fe_count_{kind}"),)
            st.caption("Cut points are learned only from training values; equal/duplicate boundaries may reduce the number of distinct bins.")
        elif kind=="rare":
            params=(int(st.number_input("Minimum training category frequency",1,100000,5,step=1,key="fe_minfreq")),
                    int(st.number_input("Maximum retained categories",1,99,20,step=1,key="fe_maxcats")))
            st.caption("Rare and unseen categories are grouped; missing values remain missing.")
        elif kind=="split":
            params=(st.text_input("Literal delimiter",value=",",key="fe_delimiter"),
                    int(st.number_input("Part (starting at 1)",1,20,1,step=1,key="fe_part")))
        elif kind=="between":
            params=(st.text_input("Start delimiter",value=",",key="fe_start_delimiter"),
                    st.text_input("End delimiter",value=".",key="fe_end_delimiter"))
            st.caption("For 'Surname, Mr. Given name', these defaults extract 'Mr'.")
        elif kind=="sum":
            params=(float(st.number_input("Add offset",value=0.0,key="fe_offset",help="Use 1 for family size including the passenger.")),)
        elif kind=="flag":
            params=(st.selectbox("Comparison",["<","<=","==",">=",">"],index=2,key="fe_compare"),
                    float(st.number_input("Threshold",value=0.0,key="fe_threshold")))
        elif kind=="letters":
            st.caption("First contiguous ASCII letter sequence, converted to uppercase; absent letters stay missing.")
        elif kind=="number":
            st.caption("First digit sequence as a number; no digits stays missing.")
        elif kind=="ratio":
            st.caption("Zero denominators or missing operands return missing rather than infinity.")
        elif kind=="log1p":
            st.caption("Values ≤ −1 return missing.")
        if invalid:
            st.warning(invalid)
        if st.button("Add feature to recipe",type="primary",disabled=bool(invalid) or len(all_rules)>=MAX_RULES,key="fe_add"):
            new=Rule(feature_name.strip(),kind,(src,other) if other is not None else (src,),params)
            try:
                validate_rules(df.columns,tuple(all_rules+[new]))
                st.session_state.feature_rules=tuple(all_rules+[new])
                st.session_state.pending_feature=new.name
                st.session_state.pop("feature_preview",None)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    st.subheader("Feature recipe")
    if not all_rules:
        st.info("Add your first feature to start a recipe.")
        return
    display=pd.DataFrame([{"Feature":r.name,"Transformation":r.kind,"Original fields":", ".join(r.sources),
                           "Settings":str(r.params) if r.params else "Fixed",
                           "Available":"No – uses current target" if target in r.sources else "Yes"} for r in all_rules])
    table(display,hide_index=True,width="stretch")
    remove=st.selectbox("Feature to remove",[r.name for r in all_rules],key="fe_remove_name")
    a,b=st.columns(2)
    with a:
        if st.button("Remove selected feature",key="fe_remove"):
            st.session_state.feature_rules=tuple(r for r in all_rules if r.name!=remove)
            st.session_state.pop("feature_preview",None)
            st.rerun()
    with b:
        if st.button("Clear recipe",key="fe_clear"):
            clear_recipe()
            st.rerun()
    st.download_button("Export recipe specification (JSON)",
            json.dumps([{"name":r.name,"kind":r.kind,"sources":r.sources,"params":r.params} for r in all_rules],indent=2),
            "feature_recipe.json",mime="application/json",key="fe_recipe_json",on_click="ignore")
    active=tuple(r for r in all_rules if target not in r.sources)
    if not active:
        st.warning("All rules use the current target and are unavailable.")
        return
    st.caption("Preview learns rules on up to 2,000 rows from the original training partition; this is illustrative, not the final fitted model. Actual training samples and CV folds may learn different cut points.")
    preview_key=(source_id,target,task,test,seed,active)
    if st.button("Preview engineered features (training sample)",key="fe_preview"):
        st.session_state.pop("feature_preview",None)
        try:
            chosen=[r.name for r in active]
            raw=validate_selection(df,target,chosen,active)
            valid=np.flatnonzero(df[target].notna().to_numpy())
            if len(valid)<12:
                raise ValueError("At least 12 labeled rows are needed.")
            labels=df[target].iloc[valid]
            y=LabelEncoder().fit_transform(labels.astype(str)) if task=="Classification" else pd.to_numeric(labels,errors="raise").to_numpy()
            train,_=train_test_split(np.arange(len(valid)),test_size=test,random_state=seed,
                                     stratify=y if task=="Classification" else None)
            train=train[sample_positions(y[train],2000,seed,task=="Classification")]
            sample=df.iloc[valid[train]][raw]
            fe=FeatureEngineer(tuple(chosen),active,tuple(c for c in raw if is_numeric(df[c])))
            fe.fit(sample)
            small=sample.head(30)
            preview=pd.concat([small,fe.transform(small)],axis=1)
            st.session_state.feature_preview=(preview_key,preview,fe.describe())
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Feature preview failed: {type(exc).__name__}")
    stored=st.session_state.get("feature_preview")
    if stored and stored[0]==preview_key:
        table(stored[1],hide_index=True,width="stretch")
        table(stored[2],hide_index=True,width="stretch")
        st.download_button("Export preview CSV",safe_csv(stored[1]),"feature_preview.csv",key="fe_preview_csv",on_click="ignore")

def manual_raw_values(df,fields,key):
    """Show only original input fields, including raw high-cardinality text and missing values."""
    values={}
    columns=st.columns(2)
    for i,name in enumerate(fields):
        with columns[i%2]:
            series=df[name]
            if is_numeric(series):
                observed=series.replace([np.inf,-np.inf],np.nan).dropna()
                default=float(observed.median()) if len(observed) else 0.
                value=st.number_input(name,value=default,format="%.6f",key=f"{key}_num_{i}")
                missing=st.checkbox(f"{name}: missing",value=False,key=f"{key}_missing_{i}")
                values[name]=np.nan if missing else value
            else:
                observed=series.dropna()
                example=str(observed.iloc[0])[:80] if len(observed) else ""
                value=st.text_input(name,value=example,key=f"{key}_text_{i}",
                                    help="Enter the original value, even if unseen during training. Leave blank for missing.")
                values[name]=value if value.strip() else np.nan
    return values
