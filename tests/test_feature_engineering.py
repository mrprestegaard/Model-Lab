import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.base import clone
from feature_engineering import Rule, FeatureEngineer, validate_selection, required_inputs
from engine import train
from neural import train_network, NetworkConfig, _split, VAL_CAP
from performance import sample_positions
from diagnostics import ols_inference

def titanic_like(n=420):
    rng=np.random.default_rng(52)
    fare=rng.gamma(2,20,n)
    deck=rng.choice(["A","B","C","D"],n)
    cabin=[f"{d}{i}" if i%7 else None for i,d in enumerate(deck)]
    name=[f"Surname{i}, {'Mr' if i%2 else 'Mrs'}. Name" for i in range(n)]
    survived=(fare+30*(deck=="A")+rng.normal(0,35,n)>45).astype(int)
    return pd.DataFrame({"PassengerId":np.arange(n),"Fare":fare,"Cabin":cabin,"Name":name,
                         "SibSp":rng.integers(0,3,n),"Parch":rng.integers(0,3,n),"Survived":survived})

RULES=(Rule("Fare_Bucket","quantile_bins",("Fare",),(4,)),
       Rule("Cabin_Deck","letters",("Cabin",)),
       Rule("Cabin_Known","missing",("Cabin",)),
       Rule("Title","between",("Name",),(",", ".")))
FEATURES=("Fare_Bucket","Cabin_Deck","Cabin_Known","Title")

class FeatureTests(unittest.TestCase):
    def test_fixed_rules_and_unseen_values(self):
        df=pd.DataFrame({"Fare":[0.,10.,30.,100.,np.nan],"Cabin":["A123","C134",None,"B3 D4","F"],"Name":["Jones, Mr. Bob","B, Mrs. K",None,"No delimiter","X, Dr. X"],
                         "SibSp":[0,1,1,0,0],"Parch":[0,1,0,1,0]})
        rules=(Rule("bucket","custom_bins",("Fare",),((10.,30.,100.),("Low","Moderate","High","Premium"))),
               Rule("deck","letters",("Cabin",)),Rule("num","number",("Cabin",)),Rule("missing","missing",("Cabin",)),
               Rule("title","between",("Name",),(",", ".")),Rule("family","sum",("SibSp","Parch"),(1.,)),
               Rule("fare_per","ratio",("Fare","SibSp")),Rule("alone","flag",("SibSp",),("==",0.)),
               Rule("log","log1p",("Fare",)),Rule("part","split",("Name",),(",",2)),Rule("length","length",("Cabin",)))
        names=tuple(r.name for r in rules)
        fe=FeatureEngineer(names,rules,("Fare","SibSp","Parch")).fit(df)
        out=fe.transform(df)
        self.assertEqual(out.bucket.iloc[:4].tolist(),["Low","Moderate","High","Premium"])
        self.assertTrue(pd.isna(out.bucket.iloc[4]))
        self.assertEqual(out.deck.iloc[1],"C")
        self.assertEqual(out.num.iloc[1],134)
        self.assertEqual(out.num.iloc[3],3)
        self.assertEqual(out.missing.tolist(),[0.,0.,1.,0.,0.])
        self.assertEqual(out.title.iloc[0],"Mr")
        self.assertEqual(out.family.iloc[1],3)
        self.assertTrue(pd.isna(out.fare_per.iloc[0]))
        self.assertEqual(out.alone.iloc[0],1)
        self.assertEqual(out.part.iloc[0],"Mr. Bob")
        future=pd.DataFrame({"Fare":[1e6,-10],"Cabin":["Z999",None],"Name":["Foo, Dr. Z","Bar, Ms. D"],"SibSp":[1,0],"Parch":[0,0]})
        self.assertEqual(fe.transform(future).bucket.tolist(),["Premium","Low"])
        self.assertEqual(fe.transform(future).deck.iloc[0],"Z")
        self.assertNotIn("learned_",clone(fe).__dict__)

    def test_learned_rules_are_frozen(self):
        df=pd.DataFrame({"Fare":[1.,2.,3.,4.,5.,6.],"Cabin":["A","A","B","B","C","D"]})
        rules=(Rule("bucket","quantile_bins",("Fare",),(3,)),Rule("width","equal_bins",("Fare",),(2,)),
               Rule("group","rare",("Cabin",),(2,2)))
        fe=FeatureEngineer(("bucket","width","group"),rules,("Fare",)).fit(df)
        before=fe.learned_.copy()
        d=pd.DataFrame({"Fare":[1000.,-1000.,np.nan],"Cabin":["NEW","A",None]})
        out=fe.transform(d)
        self.assertEqual(out.bucket.iloc[0],"Bucket 3")
        self.assertEqual(out.bucket.iloc[1],"Bucket 1")
        self.assertEqual(out.group.iloc[0],"Other (grouped)")
        self.assertEqual(out.group.iloc[1],"A")
        self.assertTrue(pd.isna(out.group.iloc[2]))
        self.assertEqual(fe.learned_,before)

    def test_titanic_style_training_and_cv_refits(self):
        df=titanic_like(); seen=[]
        original=FeatureEngineer.fit
        def record(fe,X,y=None):
            seen.append(tuple(X.index))
            return original(fe,X,y)
        with patch.object(FeatureEngineer,"fit",record):
            result=train(df,"Survived",FEATURES,"Classification",.20,52,3,return_details=True,
                         selected_models=["Logistic Regression","Histogram Gradient Boosting"],feature_rules=RULES)
        metrics,models,X,y,enc,detail=result
        self.assertEqual(set(models),{"Logistic Regression","Histogram Gradient Boosting"})
        self.assertTrue(metrics["CV mean"].notna().all())
        holdout=set(X.index)
        self.assertTrue(all(not holdout.intersection(ix) for ix in seen))
        self.assertEqual(len(seen),8) # final fit + three distinct CV fits per model
        self.assertEqual(tuple(X.columns),("Fare","Cabin","Name"))
        fe=models["Logistic Regression"].named_steps["features"]
        cut=fe.learned_["Fare_Bucket"][0]
        np.testing.assert_allclose(cut,np.quantile(detail["X_train"].Fare,[.25,.5,.75]))
        # Incoming CSV has ONLY original features; bogus precomputed fields are ignored.
        future=pd.DataFrame({"Fare":[20.,120.,12.],"Cabin":["Z999",None,"C134"],"Name":["X, Dr. Alice","Y, Mr. Bob","Y, Mrs. B"]})
        for model in models.values():
            p=model.predict(future)
            np.testing.assert_array_equal(p,model.predict(future.assign(Fare_Bucket="WRONG")))
            self.assertEqual(model.predict_proba(future).shape,(3,2))

    def test_neural_uses_same_raw_schema_and_holdout(self):
        df=titanic_like()
        config=NetworkConfig(layers=(8,),epochs=3,row_cap=2000)
        r=train_network(df,"Survived",FEATURES,"Classification",config=config,feature_rules=RULES)
        pos,y,enc,tr,v,h=_split(df,"Survived",FEATURES,"Classification",.20,52)
        tr=tr[sample_positions(y[tr],config.row_cap,52,True)]
        np.testing.assert_array_equal(r.holdout_positions,pos[h])
        np.testing.assert_allclose(r.feature_engineer.learned_["Fare_Bucket"][0],np.quantile(df.Fare.iloc[pos[tr]],[.25,.5,.75]))
        future=df.iloc[:4][["Fare","Cabin","Name"]].copy()
        future["Cabin"]=["Z10","U90",None,"A123"]
        self.assertEqual(r.features,("Fare","Cabin","Name"))
        np.testing.assert_array_equal(r.predict(future),r.predict(future.assign(Fare_Bucket="not used")))
        self.assertEqual(r.predict(future,probability=True).shape,(4,2))

    def test_guards_and_ols_inference(self):
        df=titanic_like()
        self.assertEqual(required_inputs(FEATURES,RULES),["Fare","Cabin","Name"])
        with self.assertRaises(ValueError):
            validate_selection(df,"Survived",["leak"],(Rule("leak","missing",("Survived",)),))
        with self.assertRaises(ValueError):
            train(df,"Survived",["Cabin"],"Classification",folds=0,selected_models=["Logistic Regression"])
        with self.assertRaises(ValueError):
            validate_selection(df,"Survived",["x"],(Rule("x","custom_bins",("Fare",),((10.,10.),("a","b","c"))),))
        rng=np.random.default_rng(52); df=pd.DataFrame({"x":rng.uniform(0,5,150),"z":rng.normal(size=150)})
        df["y"]=3*np.log1p(df.x)+rng.normal(size=150)
        result=train(df,"y",["xlog","z"],"Regression",folds=0,selected_models=["Ordinary Least Squares"],
                     return_details=True,feature_rules=(Rule("xlog","log1p",("x",)),))
        stat=ols_inference(result[1]["Ordinary Least Squares"],result[5]["X_train"],result[5]["y_train"])
        self.assertEqual(len(stat["coefficients"]),3)

if __name__=="__main__":
    unittest.main()
