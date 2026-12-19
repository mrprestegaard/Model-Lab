import streamlit as st
import pandas as pd
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from engine import demo, train

st.set_page_config(page_title='ModelLab',page_icon='🧪',layout='wide')


# --------------------------------------------------
# Custom ModelLab navigation styling
# --------------------------------------------------

st.markdown("""
<style>

    /* Navigation bar container */
    [data-testid="stTabs"] [role="tablist"] {
        display: flex !important;
        width: 100% !important;
        gap: 12px !important;
        padding: 10px !important;
        background-color: #E6DCF6 !important;
        border-radius: 12px !important;
        margin-top: 10px !important;
        margin-bottom: 24px !important;
    }

    /* Individual navigation buttons */
    [data-testid="stTabs"] [role="tab"] {
        flex: 1 0 auto !important;
        min-height: 65px !important;
        padding: 12px 24px !important;
        border-radius: 8px !important;
        background-color: transparent !important;
        color: #30243F !important;
        justify-content: center !important;
        font-size: 20px !important;
        font-weight: 700 !important;
    }

    /* Navigation button text */
    [data-testid="stTabs"] [role="tab"] p,
    [data-testid="stTabs"] [role="tab"] span {
        font-size: 20px !important;
        font-weight: 700 !important;
        color: inherit !important;
    }

    /* Currently selected tab */
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        background-color: #7854AD !important;
        color: #FFFFFF !important;
    }

    /* Hover effect */
    [data-testid="stTabs"] [role="tab"]:hover:not([aria-selected="true"]) {
        background-color: #D5C2ED !important;
        color: #30243F !important;
    }

    /* Remove default Streamlit tab underline */
    [data-baseweb="tab-highlight"],
    [data-baseweb="tab-border"] {
        display: none !important;
    }

</style>
""", unsafe_allow_html=True)

st.title('ModelLab | Machine Learning Studio')
st.caption('Explore → Train → Evaluate → Explain → Predict')
with st.sidebar:
    task=st.radio('Problem type',['Classification','Regression'])
    upload=st.file_uploader('Upload CSV (optional)',type='csv')
    test=st.slider('Holdout fraction',.15,.40,.25,.05)
    seed=st.number_input('Random seed',0,99999,42)
try:
    df=pd.read_csv(upload) if upload else demo(task)
except Exception as e:
    st.error(str(e)); st.stop()
if df.empty or len(df.columns)<2:
    st.error('Provide a dataset with at least two columns and multiple rows.'); st.stop()
with st.sidebar:
    target=st.selectbox('Target',df.columns,index=len(df.columns)-1)
    features=st.multiselect('Features (exclude IDs and leakage)',[c for c in df if c!=target],default=[c for c in df if c!=target])
    run=st.button('Train models',type='primary',disabled=not features)
key=(task,target,tuple(features),test,seed,int(pd.util.hash_pandas_object(df,index=True).sum()))
explore,evaluate,explain,predict=st.tabs(['Explore','Evaluate','Explain','Predict'])
with explore:
    a,b,c=st.columns(3); a.metric('Rows',len(df)); b.metric('Columns',len(df.columns)); c.metric('Missing cells',int(df.isna().sum().sum()))
    st.dataframe(df.head(100),use_container_width=True)
    st.dataframe(pd.DataFrame({'Type':df.dtypes.astype(str),'Missing %':df.isna().mean()*100,'Unique':df.nunique()}))
    col=st.selectbox('Inspect distribution',df.columns)
    if pd.api.types.is_numeric_dtype(df[col]):
        counts,edges=np.histogram(df[col].dropna().replace([np.inf,-np.inf],np.nan).dropna(),bins=20); st.bar_chart(pd.Series(counts,index=edges[:-1]))
    else: st.bar_chart(df[col].value_counts().head(20))
if run:
    st.session_state.pop('result',None)
    try:
        with st.spinner('Training models…'):
            st.session_state.result=(key,train(df,target,features,task,test,int(seed)))
    except Exception as e: st.error(f'Training failed: {e}')
result=st.session_state.get('result')
if not result or result[0]!=key:
    with evaluate: st.info('Train models to see holdout results.')
    st.stop()
metrics,models,X,y,enc=result[1]
with evaluate:
    st.subheader('Holdout comparison'); st.dataframe(metrics,hide_index=True)
    st.caption('Both models use the same holdout. Use a separate final test set for unbiased evaluation after model selection.')
    name=st.selectbox('Inspect model',list(models)); model=models[name]; p=model.predict(X)
    if enc is not None:
        st.write('Confusion matrix (rows: actual, columns: predicted)'); st.dataframe(pd.DataFrame(confusion_matrix(y,p,labels=range(len(enc.classes_))),index=enc.classes_,columns=enc.classes_))
    else: st.scatter_chart(pd.DataFrame({'Actual':y,'Predicted':p}),x='Actual',y='Predicted')
    st.download_button('Export metrics',metrics.to_csv(index=False),'metrics.csv')
with explain:
    st.subheader('Permutation feature importance')
    if st.button('Calculate importance'):
        with st.spinner('Permuting holdout features…'):
            imp=permutation_importance(model,X,y,n_repeats=5,random_state=int(seed),scoring='f1_weighted' if enc is not None else 'neg_mean_absolute_error')
            st.bar_chart(pd.Series(imp.importances_mean,index=features).sort_values(ascending=False))
    st.caption('Importance measures predictive reliance, not causation; correlated features can share importance.')
def predict_rows(rows):
    inputs = rows[features]
    out = rows.copy()
    values = model.predict(inputs)
    out['prediction'] = enc.inverse_transform(values) if enc is not None else values
    if enc is not None:
        probabilities = model.predict_proba(inputs)
        for i, label in enumerate(enc.classes_):
            out[f'probability_{label}'] = probabilities[:, i]
    return out

with predict:
    st.subheader('Generate predictions')
    st.caption(f'Using: {name}')
    method = st.radio('Prediction method', ['Manual input', 'Batch CSV'], horizontal=True)
    if method == 'Manual input':
        st.write('Enter values for the selected model features.')
        form_key = f'manual_{key}'
        with st.form(form_key):
            values = {}
            columns = st.columns(2)
            for i, feature in enumerate(features):
                series = df[feature]
                with columns[i % 2]:
                    if pd.api.types.is_numeric_dtype(series):
                        observed = series.replace([np.inf, -np.inf], np.nan).dropna()
                        default = float(observed.median()) if not observed.empty else 0.0
                        help_text = (f'Observed range: {observed.min():g} to {observed.max():g}'
                                     if not observed.empty else 'No observed numeric values.')
                        if pd.api.types.is_integer_dtype(series):
                            values[feature] = st.number_input(feature, value=int(round(default)), step=1, help=help_text, key=f'{form_key}_{i}')
                        else:
                            values[feature] = st.number_input(feature, value=default, format='%.6f', help=help_text, key=f'{form_key}_{i}')
                    else:
                        options = series.dropna().unique().tolist()
                        if options:
                            values[feature] = st.selectbox(feature, options, key=f'{form_key}_{i}')
                        else:
                            st.caption(f'{feature}: no observed categories; using missing value.')
                            values[feature] = np.nan
            submitted = st.form_submit_button('Generate prediction', type='primary')
        if submitted:
            try:
                out = predict_rows(pd.DataFrame([values], columns=features))
                prediction = out['prediction'].iloc[0]
                st.metric('Predicted outcome', str(prediction) if enc is not None else f'{prediction:,.4f}')
                if enc is not None:
                    st.write('Estimated class probabilities')
                    for label in enc.classes_:
                        probability = float(out[f'probability_{label}'].iloc[0])
                        st.write(f'{label}: {probability:.1%}')
                        st.progress(probability)
                st.dataframe(out, hide_index=True)
                st.download_button('Export prediction', out.to_csv(index=False), 'manual_prediction.csv', key='manual_export')
            except Exception as e:
                st.error(f'Prediction failed: {e}')
    else:
        st.download_button('Download input template', df[features].head(5).to_csv(index=False), 'template.csv')
        new = st.file_uploader('Prediction CSV', type='csv', key='prediction')
        if new:
            try:
                rows = pd.read_csv(new)
                missing = [feature for feature in features if feature not in rows.columns]
                if missing:
                    st.error('Missing required features: ' + ', '.join(missing))
                else:
                    out = predict_rows(rows)
                    st.dataframe(out)
                    st.download_button('Export predictions', out.to_csv(index=False), 'predictions.csv')
            except Exception as e:
                st.error(str(e))
