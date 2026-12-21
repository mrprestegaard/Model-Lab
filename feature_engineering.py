"""Declarative, cloneable feature recipes. Learn every data-dependent rule only in fit."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from performance import MAX_FEATURES, MAX_CATEGORIES

MAX_RULES = 20
MAX_BUCKETS = 20
MAX_RAW_FIELDS = 50
NUMERIC_OUTPUTS = {"number", "missing", "sum", "ratio", "log1p", "flag", "length"}
CATEGORICAL_OUTPUTS = {"custom_bins", "equal_bins", "quantile_bins", "letters", "split", "between", "rare"}
NUMERIC_INPUTS = {"custom_bins", "equal_bins", "quantile_bins", "sum", "ratio", "log1p", "flag"}

@dataclass(frozen=True)
class Rule:
    name: str
    kind: str
    sources: tuple
    params: tuple = ()

def is_numeric(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)

def validate_rules(columns, rules, target=None):
    columns=set(columns)
    if len(rules)>MAX_RULES:
        raise ValueError(f"At most {MAX_RULES} feature engineering rules are allowed.")
    seen=set()
    for rule in rules:
        if not isinstance(rule,Rule):
            raise ValueError("Invalid feature rule.")
        if not rule.name.strip() or rule.name.strip()!=rule.name or len(rule.name)>80 or rule.name in columns or rule.name in seen or rule.name=="prediction" or rule.name.startswith("probability_"):
            raise ValueError("Engineered names must be nonempty, unique and different from original columns (80 characters maximum).")
        seen.add(rule.name)
        if rule.kind not in NUMERIC_OUTPUTS|CATEGORICAL_OUTPUTS:
            raise ValueError("Unsupported transformation.")
        required=2 if rule.kind in ("sum","ratio") else 1
        if len(rule.sources)!=required or any(c not in columns or c==target for c in rule.sources):
            raise ValueError("Rules must use original input columns, never the target or another engineered feature.")
        p=rule.params
        if rule.kind=="custom_bins":
            if len(p)!=2:
                raise ValueError("Provide boundaries and labels.")
            edges,labels=p
            if not 1<=len(edges)<MAX_BUCKETS or len(labels)!=len(edges)+1 or not np.isfinite(edges).all() or not np.all(np.diff(edges)>0):
                raise ValueError("Custom boundaries must be finite, strictly increasing, and define 2–20 buckets.")
            if len(set(labels))!=len(labels) or any(not str(v).strip() or len(str(v))>80 for v in labels):
                raise ValueError("Bucket labels must be distinct and nonempty (80 characters maximum).")
        elif rule.kind in ("equal_bins","quantile_bins"):
            if len(p)!=1 or not isinstance(p[0],int) or not 2<=p[0]<=MAX_BUCKETS:
                raise ValueError("Choose 2–20 buckets.")
        elif rule.kind=="rare":
            if len(p)!=2 or not 1<=int(p[0])<=100000 or not 1<=int(p[1])<MAX_CATEGORIES:
                raise ValueError("Choose a positive minimum frequency and up to 99 retained categories.")
        elif rule.kind=="split":
            if len(p)!=2 or not 1<=len(p[0])<=20 or not isinstance(p[1],int) or not 1<=p[1]<=20:
                raise ValueError("Enter a literal delimiter and a part number from 1–20.")
        elif rule.kind=="between":
            if len(p)!=2 or any(not 1<=len(x)<=20 for x in p):
                raise ValueError("Enter two nonempty literal delimiters.")
        elif rule.kind=="sum":
            if len(p)!=1 or not np.isfinite(p[0]):
                raise ValueError("Provide a finite sum offset.")
        elif rule.kind=="flag":
            if len(p)!=2 or p[0] not in ("<","<=","==",">=",">") or not np.isfinite(p[1]):
                raise ValueError("Provide a valid numeric comparison.")
        elif p:
            raise ValueError("Unexpected transformation settings.")

def required_inputs(features, rules=()):
    lookup={r.name:r for r in rules}
    result=[]
    for name in features:
        for c in lookup[name].sources if name in lookup else (name,):
            if c not in result:
                result.append(c)
    return result

def validate_selection(df,target,features,rules=()):
    validate_rules(df.columns,rules,target)
    if not features or len(features)>MAX_FEATURES or len(features)!=len(set(features)) or target in features:
        raise ValueError(f"Select 1–{MAX_FEATURES} distinct modeling features, excluding the target.")
    allowed=set(df.columns)|{r.name for r in rules}
    if any(c not in allowed for c in features):
        raise ValueError("Selected features are no longer available.")
    raw=required_inputs(features,rules)
    if len(raw)>MAX_RAW_FIELDS:
        raise ValueError(f"Selected features require more than {MAX_RAW_FIELDS} original input columns.")
    for r in rules:
        if r.name in features and r.kind in NUMERIC_INPUTS and any(not is_numeric(df[c]) for c in r.sources):
            raise ValueError(f"{r.name}: choose numeric source columns.")
    return raw

def feature_kinds(df,features,rules=()):
    lookup={r.name:r for r in rules}
    num=[c for c in features if (lookup[c].kind in NUMERIC_OUTPUTS if c in lookup else is_numeric(df[c]))]
    return num,[c for c in features if c not in num]

def _numbers(s):
    return pd.to_numeric(s,errors="raise").astype(float).replace([np.inf,-np.inf],np.nan)

def _text(s):
    # Keep missing values as np.nan for sklearn imputers. Normalize nonmissing values consistently.
    text=s.astype("string").astype(object)
    return text.where(pd.notna(text),np.nan)

def _split_part(s,delimiter,part):
    # Literal split, bounded number of pieces per row. No user-supplied regex.
    return s.map(lambda v: (lambda parts: parts[part-1].strip() or np.nan if len(parts)>=part else np.nan)(v.split(delimiter,part)) if pd.notna(v) else np.nan)

def _between(s,left,right):
    def extract(v):
        if pd.isna(v): return np.nan
        _,found,rest=v.partition(left)
        if not found: return np.nan
        piece,found,_=rest.partition(right)
        return (piece.strip() or np.nan) if found else np.nan
    return s.map(extract)

class FeatureEngineer(TransformerMixin,BaseEstimator):
    """Output only selected model features. Fit bins and category maps on the given training fold."""
    def __init__(self,features, rules=(), raw_numeric=()):
        # sklearn.clone requires verbatim constructor parameters.
        self.features=features
        self.rules=rules
        self.raw_numeric=raw_numeric

    def _normalize(self,X):
        missing=[c for c in self.raw_features_ if c not in X]
        if missing:
            raise ValueError("Missing required original fields: "+", ".join(missing))
        data={}
        for c in self.raw_features_:
            data[c]=_numbers(X[c]) if c in self.raw_numeric else _text(X[c])
        return pd.DataFrame(data,index=X.index)

    def fit(self,X,y=None):
        self.raw_features_=tuple(required_inputs(self.features,self.rules))
        self.active_rules_=tuple(r for r in self.rules if r.name in self.features)
        raw=self._normalize(X)
        self.learned_={}
        for r in self.active_rules_:
            if r.kind in ("custom_bins","equal_bins","quantile_bins"):
                if r.kind=="custom_bins":
                    edges,labels=r.params
                else:
                    v=_numbers(raw[r.sources[0]]).dropna().to_numpy()
                    if not len(v):
                        raise ValueError(f"{r.name}: no observed numeric training values.")
                    n=r.params[0]
                    if r.kind=="equal_bins":
                        edges=np.linspace(v.min(),v.max(),n+1)[1:-1]
                    else:
                        edges=np.quantile(v,np.linspace(0,1,n+1)[1:-1])
                    edges=tuple(float(e) for e in np.unique(edges) if v.min()<e<v.max())
                    labels=tuple(f"Bucket {i+1}" for i in range(len(edges)+1))
                self.learned_[r.name]=(tuple(edges),tuple(labels))
            elif r.kind=="rare":
                # deterministically break frequency ties by category text.
                counts=_text(raw[r.sources[0]]).dropna().value_counts()
                ordered=sorted(counts.items(),key=lambda p:(-p[1],str(p[0])))
                kept=tuple(str(c) for c,n in ordered if n>=r.params[0])[:r.params[1]]
                other="Other (grouped)"
                while other in kept:
                    other+="_"
                self.learned_[r.name]=(kept,other)
        out=self._apply(raw)
        for c in out:
            if out[c].isna().all():
                raise ValueError(f"{c}: no observed training values after feature engineering.")
            if not is_numeric(out[c]) and out[c].nunique()>MAX_CATEGORIES:
                raise ValueError(f"{c}: more than {MAX_CATEGORIES} categories. Group rare values or deselect the original field.")
        self.feature_names_in_=np.asarray(self.raw_features_,dtype=object)
        self.n_features_in_=len(self.raw_features_)
        return self

    def _apply(self,raw):
        outputs={}
        for r in self.active_rules_:
            a=raw[r.sources[0]]; k=r.kind
            if k in ("custom_bins","equal_bins","quantile_bins"):
                n=_numbers(a)
                edges,labels=self.learned_[r.name]
                values=np.asarray(labels,dtype=object)[np.searchsorted(edges,n.to_numpy(),side="right")]
                s=pd.Series(values,index=raw.index,dtype=object).where(n.notna(),np.nan)
            elif k=="rare":
                t=_text(a); kept,other=self.learned_[r.name]
                s=t.where(t.isin(kept),other).where(t.notna(),np.nan)
            elif k=="letters":
                s=_text(a).str.extract(r"([A-Za-z]+)",expand=False).str.upper()
            elif k=="number":
                s=pd.to_numeric(_text(a).str.extract(r"(\d+)",expand=False),errors="coerce")
            elif k=="split":
                s=_split_part(_text(a),*r.params)
            elif k=="between":
                s=_between(_text(a),*r.params)
            elif k=="missing":
                s=a.isna().astype(float)
            elif k=="length":
                s=_text(a).str.len().astype(float)
            elif k=="sum":
                s=_numbers(a)+_numbers(raw[r.sources[1]])+r.params[0]
            elif k=="ratio":
                b=_numbers(raw[r.sources[1]]); s=_numbers(a)/b.where(b!=0)
            elif k=="log1p":
                n=_numbers(a); s=np.log1p(n.where(n>-1))
            elif k=="flag":
                op,v=r.params; n=_numbers(a)
                s={"<":n.lt,"<=":n.le,"==":n.eq,">=":n.ge,">":n.gt}[op](v).astype(float).where(n.notna(),np.nan)
            if k in NUMERIC_OUTPUTS:
                s=_numbers(s)
            else:
                s=_text(s)
            outputs[r.name]=s
        return pd.DataFrame({c:outputs[c] if c in outputs else raw[c] for c in self.features},index=raw.index)

    def transform(self,X):
        check_is_fitted(self,"learned_")
        return self._apply(self._normalize(X))

    def get_feature_names_out(self,input_features=None):
        check_is_fitted(self,"learned_")
        return np.asarray(self.features,dtype=object)

    def describe(self):
        """Describe fitted rule settings without recomputing them."""
        check_is_fitted(self,"learned_")
        rows=[]
        for r in self.active_rules_:
            if r.kind in ("custom_bins","equal_bins","quantile_bins"):
                edges,labels=self.learned_[r.name]
                setting="; ".join(f"{label}: {lo} to < {hi}" for label,lo,hi in zip(labels,("-inf",*edges),(*edges,"+inf")))
            elif r.kind=="rare":
                kept,other=self.learned_[r.name]
                setting=f"{len(kept)} retained categories; unseen/rare → {other}"
            else:
                setting=", ".join(map(str,r.params)) or "Fixed transformation"
            rows.append({"Feature":r.name,"Transformation":r.kind,"Original fields":", ".join(r.sources),"Fitted settings":setting})
        return pd.DataFrame(rows,columns=["Feature","Transformation","Original fields","Fitted settings"])
