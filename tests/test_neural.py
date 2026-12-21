import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from engine import demo
from neural import NetworkConfig, train_network, parameter_count, validate_config

class NeuralTests(unittest.TestCase):
    def test_classification_holdout_and_predictions(self):
        df=demo("Classification")
        target=df.columns[-1]; features=list(df.columns[:5])
        cfg=NetworkConfig(layers=(8,),epochs=4,row_cap=2000)
        r=train_network(df,target,features,"Classification",.20,52,cfg)
        _,expected=train_test_split(np.arange(len(df)),test_size=.20,random_state=52,stratify=df[target].astype(str))
        np.testing.assert_array_equal(r.holdout_positions,expected)
        self.assertEqual(r.train_rows+r.validation_rows+len(expected),len(df))
        self.assertEqual(r.parameters,parameter_count(5,(8,),1))
        p=r.predict(df.iloc[:8],probability=True)
        self.assertEqual(p.shape,(8,2)); np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-6)
        self.assertTrue(set(r.predict(df.iloc[:8])).issubset(set(r.encoder.classes_)))
        self.assertLessEqual(r.best_epoch,len(r.history))
        self.assertEqual(r.best_epoch,int(r.history.loc[r.history["Validation loss"].idxmin(),"Epoch"]))

    def test_regression_original_units(self):
        df=demo("Regression")
        r=train_network(df,df.columns[-1],list(df.columns[:5]),"Regression",config=NetworkConfig(layers=(8,),epochs=4))
        self.assertTrue(np.isfinite(r.predict(df.iloc[:10])).all())
        self.assertTrue(np.isfinite(r.metrics["RMSE"]))
        self.assertGreater(r.metrics["RMSE"],1.)
        self.assertEqual(len(r.holdout_predicted),len(r.holdout_actual))

    def test_multiclass_unseen_category_and_caps(self):
        rng=np.random.default_rng(0); n=9000
        df=pd.DataFrame({"x":rng.normal(size=n),"kind":rng.choice(["a","b","c"],n),"y":np.tile(["one","two","three"],n//3)})
        r=train_network(df,"y",["x","kind"],"Classification",config=NetworkConfig(layers=(8,),epochs=2,row_cap=2000))
        self.assertEqual(r.train_rows,2000); self.assertEqual(len(r.holdout_actual),1800)
        p=r.predict(pd.DataFrame({"x":[1.,2.],"kind":["new","a"]}),probability=True)
        self.assertEqual(p.shape,(2,3)); np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-6)

    def test_resource_guards(self):
        with self.assertRaises(ValueError): validate_config(NetworkConfig(layers=(128,)))
        with self.assertRaises(ValueError): validate_config(NetworkConfig(epochs=51))
        df=demo("Classification")
        with patch("neural.MAX_WORK",1):
            with self.assertRaisesRegex(ValueError,"CPU work budget"):
                train_network(df,df.columns[-1],list(df.columns[:5]),"Classification",config=NetworkConfig(epochs=2))
        with patch("neural.MAX_ENCODED",2):
            with self.assertRaisesRegex(ValueError,"encoded features"):
                train_network(df,df.columns[-1],list(df.columns[:5]),"Classification",config=NetworkConfig(epochs=2))
        with patch("neural.MAX_SECONDS",0):
            r=train_network(df,df.columns[-1],list(df.columns[:5]),"Classification",config=NetworkConfig(epochs=10))
            self.assertEqual(len(r.history),1)
            self.assertIn("Soft time",r.stop_reason)

    def test_no_training_auto_and_progress(self):
        df=demo("Regression"); seen=[]
        r=train_network(df,df.columns[-1],list(df.columns[:3]),"Regression",
                        config=NetworkConfig(epochs=2,early_stopping=False),progress=lambda *args:seen.append(args))
        self.assertEqual(len(seen),2)
        self.assertEqual(r.best_epoch,2)

if __name__=="__main__":
    unittest.main()
