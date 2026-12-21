"""Bounded CPU-only neural network training, independent of traditional models."""
from dataclasses import dataclass
from time import perf_counter
from copy import deepcopy
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, mean_squared_error, accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from performance import MAX_FEATURES, MAX_CATEGORIES, BATCH_ROWS, sample_positions, plot_positions
from feature_engineering import FeatureEngineer, validate_selection, feature_kinds, is_numeric

ROW_CAPS = (2000, 5000, 10000, 20000)
MAX_EPOCHS = 50
MAX_ENCODED = 256
MAX_PARAMS = 30000
MAX_WORK = 2_000_000_000  # conservative row × parameter × epoch proxy, not measured FLOPs
MAX_SECONDS = 45  # checked at epoch boundaries, not a hard timeout
VAL_CAP = 3000
LOSS_TRAIN_CAP = 3000
PATIENCE = 5
MIN_DELTA = 1e-4

@dataclass(frozen=True)
class NetworkConfig:
    layers: tuple = (32, 16)
    activation: str = "relu"
    learning_rate: float = .001
    epochs: int = 30
    batch_size: int = 256
    row_cap: int = 5000
    alpha: float = .0001
    early_stopping: bool = True

def validate_config(c):
    if not 1 <= len(c.layers) <= 3 or any(not isinstance(n, int) or not 4 <= n <= 64 for n in c.layers):
        raise ValueError("Use 1–3 hidden layers, with 4–64 neurons per layer.")
    if c.activation not in ("relu", "tanh", "logistic"):
        raise ValueError("Unsupported activation.")
    if not (1e-5 <= c.learning_rate <= .01 and 0 <= c.alpha <= .1):
        raise ValueError("Learning rate or regularization outside safe range.")
    if not isinstance(c.epochs, int) or not 1 <= c.epochs <= MAX_EPOCHS or c.batch_size not in (64, 128, 256, 512) or c.row_cap not in ROW_CAPS:
        raise ValueError("Choose a supported epoch, batch size and row limit.")

def parameter_count(inputs, layers, outputs):
    shapes = (inputs,) + tuple(layers) + (outputs,)
    return sum((a+1)*b for a,b in zip(shapes, shapes[1:]))

def normalize(rows, features, numeric):
    if any(c not in rows for c in features):
        raise ValueError("Missing required features: " + ", ".join(c for c in features if c not in rows))
    out = rows.loc[:, features].copy()
    for col in features:
        if col in numeric:
            out[col] = pd.to_numeric(out[col], errors="raise").replace([np.inf, -np.inf], np.nan)
        else:
            out[col] = out[col].map(lambda x: str(x) if pd.notna(x) else np.nan)
    return out

def _split(df,target,features,task,test,seed):
    if not features or target in features or len(set(features))!=len(features) or len(features)>MAX_FEATURES:
        raise ValueError(f"Select 1–{MAX_FEATURES} distinct features, excluding the target.")
    if task not in ("Classification","Regression"):
        raise ValueError("Select classification or regression.")
    positions=np.flatnonzero(df[target].notna().to_numpy())
    if len(positions)<24:
        raise ValueError("Neural networks need at least 24 labeled observations; more are recommended.")
    raw=df[target].iloc[positions]
    if task=="Classification":
        enc=LabelEncoder()
        y=enc.fit_transform(raw.astype(str))
        if not 2<=len(enc.classes_)<=20 or np.bincount(y).min()<3:
            raise ValueError("Use 2–20 classes with at least three labeled observations per class.")
    else:
        enc=None
        y=pd.to_numeric(raw,errors="raise").to_numpy(dtype=float)
        if not np.isfinite(y).all() or np.unique(y).size<2:
            raise ValueError("Regression needs a finite, nonconstant numeric target.")
    # Same ordered eligible rows and split as engine.train.
    a,h=train_test_split(np.arange(len(y)),test_size=test,random_state=seed,
                         stratify=y if enc is not None else None)
    if enc is not None and any(len(np.unique(y[i]))!=len(enc.classes_) for i in (a,h)):
        raise ValueError("Every class must be present in both the training and holdout partitions.")
    try:
        tr,v=train_test_split(a,test_size=.20,random_state=seed,
                              stratify=y[a] if enc is not None else None)
    except ValueError as e:
        raise ValueError("Not enough observations per class for a separate validation set.") from e
    if enc is not None and any(len(np.unique(y[i]))!=len(enc.classes_) for i in (tr,v)):
        raise ValueError("Not enough observations per class for training and validation.")
    return positions,y,enc,tr,v,h

@dataclass
class NetworkResult:
    config: NetworkConfig
    task: str
    features: tuple
    numeric: tuple
    encoder: object
    prep: object
    model: object
    target_scaler: object
    feature_engineer: object
    model_features: tuple
    history: pd.DataFrame
    metrics: dict
    holdout_actual: np.ndarray
    holdout_predicted: np.ndarray
    holdout_positions: np.ndarray
    train_rows: int
    validation_rows: int
    loss_sample_rows: int
    encoded_features: int
    parameters: int
    best_epoch: int
    stop_reason: str
    seconds: float

    def predict(self, rows, probability=False):
        if probability and self.encoder is None:
            raise ValueError("Regression does not provide class probabilities.")
        if not len(rows):
            raise ValueError("Provide at least one prediction row.")
        result=[]
        with threadpool_limits(limits=1):
            for start in range(0,len(rows),BATCH_ROWS):
                x=self.prep.transform(self.feature_engineer.transform(rows.iloc[start:start+BATCH_ROWS])).astype(np.float32)
                if probability:
                    p=self.model.predict_proba(x)
                else:
                    p=self.model.predict(x)
                    if self.encoder is None:
                        p=self.target_scaler.inverse_transform(p.reshape(-1,1)).ravel()
                    else:
                        p=self.encoder.inverse_transform(p.astype(int))
                if self.encoder is None or probability:
                    if not np.isfinite(p).all():
                        raise ValueError("Non-finite predictions; check input scale and model.")
                result.append(p)
        return np.concatenate(result)

def train_network(df,target,features,task,test=.20,seed=52,config=NetworkConfig(),progress=None,*,feature_rules=()):
    start=perf_counter()
    validate_config(config)
    features=list(features)
    raw_features=validate_selection(df,target,features,feature_rules)
    positions,y,enc,tr,v,h=_split(df,target,features,task,test,seed)
    classification=enc is not None
    tr=tr[sample_positions(y[tr],config.row_cap,seed,classification)]
    v=v[sample_positions(y[v],VAL_CAP,seed,classification)]
    raw_numeric=tuple(c for c in raw_features if is_numeric(df[c]))
    numeric,cat=feature_kinds(df,features,feature_rules)
    fe=FeatureEngineer(tuple(features),tuple(feature_rules),raw_numeric)
    with threadpool_limits(limits=1):
        xt=fe.fit_transform(df.iloc[positions[tr]][raw_features])
        xv=fe.transform(df.iloc[positions[v]][raw_features])
    counts=[xt[c].nunique() for c in cat]
    if any(n>MAX_CATEGORIES for n in counts) or len(numeric)+sum(counts)>MAX_ENCODED:
        raise ValueError(f"Network input exceeds {MAX_ENCODED} encoded features or categorical limits. Remove high-cardinality features.")
    prep=ColumnTransformer([
        ("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),list(numeric)),
        ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",dtype=np.float32))]),cat),
    ],sparse_threshold=1.)
    with threadpool_limits(limits=1):
        xt=prep.fit_transform(xt).astype(np.float32)
        xv=prep.transform(xv).astype(np.float32)
        outputs=len(enc.classes_) if classification and len(enc.classes_)>2 else 1
        n_inputs=xt.shape[1]
        params=parameter_count(n_inputs,config.layers,outputs)
        if params>MAX_PARAMS:
            raise ValueError(f"Network exceeds {MAX_PARAMS:,} trainable parameters. Reduce layers or features.")
        if (len(tr)+len(v)+min(len(tr),LOSS_TRAIN_CAP))*params*config.epochs>MAX_WORK:
            raise ValueError("Requested network exceeds the CPU work budget. Reduce rows, hidden neurons or epochs.")
        scaler=None
        yt,yv=y[tr],y[v]
        if not classification:
            if np.unique(yt).size<2: raise ValueError("Training target is constant.")
            scaler=StandardScaler().fit(yt.reshape(-1,1))
            yt=scaler.transform(yt.reshape(-1,1)).ravel().astype(np.float32)
            yv=scaler.transform(yv.reshape(-1,1)).ravel().astype(np.float32)
        common=dict(hidden_layer_sizes=config.layers,activation=config.activation,solver="adam",
                    learning_rate_init=config.learning_rate,batch_size=min(config.batch_size,len(tr)),
                    alpha=config.alpha,random_state=seed,early_stopping=False,max_iter=1,shuffle=False)
        model=MLPClassifier(**common) if classification else MLPRegressor(**common)
        rng=np.random.default_rng(seed)
        sample=sample_positions(yt,LOSS_TRAIN_CAP,seed,classification)
        xs,ys=xt[sample],yt[sample]
        def loss(x,actual):
            if classification:
                return float(log_loss(actual,model.predict_proba(x),labels=np.arange(len(enc.classes_))))
            return float(mean_squared_error(actual,model.predict(x)))
        best=np.inf
        best_model=None
        best_epoch=0
        stale=0
        records=[]
        stop="Epoch limit reached"
        for epoch in range(1,config.epochs+1):
            order=rng.permutation(len(tr))
            if classification:
                model.partial_fit(xt[order],yt[order],classes=np.arange(len(enc.classes_)))
            else:
                model.partial_fit(xt[order],yt[order])
            tl,vl=loss(xs,ys),loss(xv,yv)
            if not np.isfinite([tl,vl]).all():
                raise ValueError("Loss became non-finite. Reduce the learning rate or check input scale.")
            records.append((epoch,tl,vl))
            # Save the exact best validation checkpoint; patience resets only for meaningful improvement.
            significant=vl<best-MIN_DELTA
            if vl<best:
                best=vl
                best_epoch=epoch
                best_model=deepcopy(model)
            stale=0 if significant else stale+1
            if progress is not None:
                progress(epoch,config.epochs,tl,vl)
            if config.early_stopping and stale>=PATIENCE:
                stop="Early stopping: validation loss plateaued"
                break
            if perf_counter()-start>=MAX_SECONDS:
                stop="Soft time budget reached (checked between epochs)"
                break
        # Early stopping uses best validation checkpoint; without it use final epoch.
        if config.early_stopping:
            model=best_model
        else:
            best_epoch=len(records)
        actual=y[h]
        predicted=[]
        probs=[]
        # Full, never sampled holdout; transformations are bounded by batch size.
        for offset in range(0,len(h),BATCH_ROWS):
            ix=h[offset:offset+BATCH_ROWS]
            x=prep.transform(fe.transform(df.iloc[positions[ix]][raw_features])).astype(np.float32)
            p=model.predict(x)
            if classification:
                probs.append(model.predict_proba(x))
            else:
                p=scaler.inverse_transform(p.reshape(-1,1)).ravel()
            predicted.append(p)
        p=np.concatenate(predicted)
        if classification:
            prob=np.concatenate(probs)
            metrics={"Accuracy":accuracy_score(actual,p),"Balanced accuracy":balanced_accuracy_score(actual,p),
                     "Precision (weighted)":precision_score(actual,p,average="weighted",zero_division=0),
                     "Recall (weighted)":recall_score(actual,p,average="weighted",zero_division=0),
                     "F1 (weighted)":f1_score(actual,p,average="weighted",zero_division=0),
                     "Log loss":log_loss(actual,prob,labels=np.arange(len(enc.classes_)))}
        else:
            if not np.isfinite(p).all(): raise ValueError("Non-finite holdout predictions.")
            metrics={"MAE":mean_absolute_error(actual,p),"RMSE":mean_squared_error(actual,p)**.5,
                     "R²":r2_score(actual,p),"Mean error (actual − predicted)":float(np.mean(actual-p))}
    return NetworkResult(config,task,tuple(raw_features),raw_numeric,enc,prep,model,scaler,fe,tuple(features),
                 pd.DataFrame(records,columns=["Epoch","Training loss","Validation loss"]),metrics,
                 actual,p,positions[h],len(tr),len(v),len(sample),n_inputs,params,best_epoch,stop,perf_counter()-start)
