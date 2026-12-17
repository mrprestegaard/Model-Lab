import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.datasets import load_breast_cancer, load_diabetes

def demo(task):
    data = load_breast_cancer(as_frame=True) if task == 'Classification' else load_diabetes(as_frame=True)
    return data.frame

def train(df, target, features, task, test_size=.25, seed=42):
    data = df[features + [target]].dropna(subset=[target]).copy()
    X = data[features].replace([np.inf, -np.inf], np.nan)
    y = data[target]
    encoder = None
    if task == 'Classification':
        encoder = LabelEncoder(); y = encoder.fit_transform(y.astype(str))
        if len(encoder.classes_) < 2: raise ValueError('Choose a target with at least two classes.')
    else:
        y = pd.to_numeric(y, errors='raise')
        if not np.isfinite(y).all(): raise ValueError('Regression target must be finite.')
    a,b,c,d = train_test_split(X,y,test_size=test_size,random_state=seed,stratify=y if encoder else None)
    numeric = X.select_dtypes(include='number').columns.tolist()
    categorical = [x for x in features if x not in numeric]
    prep = ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),categorical)])
    models = {'Logistic regression':LogisticRegression(max_iter=2000),'Random forest':RandomForestClassifier(n_estimators=150,random_state=seed,n_jobs=-1)} if encoder else {'Ridge regression':Ridge(solver='lsqr'),'Random forest':RandomForestRegressor(n_estimators=150,random_state=seed,n_jobs=-1)}
    from sklearn.base import clone
    results=[]; fitted={}
    for name,model in models.items():
        pipe=Pipeline([('prep',clone(prep)),('model',model)]).fit(a,c)
        p=pipe.predict(b); fitted[name]=pipe
        metrics={'Accuracy':accuracy_score(d,p),'Weighted F1':f1_score(d,p,average='weighted')} if encoder else {'MAE':mean_absolute_error(d,p),'RMSE':mean_squared_error(d,p)**.5,'R²':r2_score(d,p)}
        results.append({'Model':name,**metrics})
    return pd.DataFrame(results),fitted,b,d,encoder
