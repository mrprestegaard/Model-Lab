import io
import unittest
import numpy as np
import pandas as pd
from engine import train
from performance import read_csv_bounded, sample_positions, predict_in_batches, profile_dataset


class PerformanceTests(unittest.TestCase):
    @staticmethod
    def dataset(n=3000):
        rng=np.random.default_rng(42)
        x=rng.normal(size=n)
        z=rng.normal(size=n)
        return pd.DataFrame({"x":x,"z":z,"group":rng.choice(["a","b","c"],n),
                             "target":(x+.5*z+rng.normal(size=n)>0).astype(int)})

    def test_holdout_stays_identical_when_training_sample_changes(self):
        df=self.dataset()
        args=(df,"target",["x","z","group"],"Classification")
        kw={"folds":0,"return_details":True,"selected_models":["Logistic Regression"]}
        _,models,X,y,_,detail=train(*args,max_train_rows=500,**kw)
        _,_,X2,y2,_,detail2=train(*args,max_train_rows=None,**kw)
        self.assertEqual(len(detail["X_train"]),500)
        self.assertEqual(detail2["training_rows"],2250)
        np.testing.assert_array_equal(X.index,X2.index)
        np.testing.assert_array_equal(y,y2)
        self.assertTrue(set(X.index).isdisjoint(detail["X_train"].index))
        self.assertEqual(list(models),["Logistic Regression"])

    def test_histogram_categorical_unseen_inference(self):
        df=self.dataset()
        _,models,X,y,_=train(df,"target",["x","z","group"],"Classification",
                              folds=0,selected_models=["Histogram Gradient Boosting"])
        m=models["Histogram Gradient Boosting"]
        X=X.copy(); X["group"]="new"
        np.testing.assert_array_equal(predict_in_batches(m,X,batch_size=37),m.predict(X))
        np.testing.assert_allclose(predict_in_batches(m,X,probability=True,batch_size=37),m.predict_proba(X))

    def test_bounded_csv(self):
        f=io.BytesIO(b"x,y\n1,2\n3,4\n5,6\n")
        with self.assertRaisesRegex(ValueError,"more than"):
            read_csv_bounded(f,max_rows=2)
        df=read_csv_bounded(f,max_rows=3)
        profile,missing,mb=profile_dataset(df)
        self.assertEqual(len(df),3)
        self.assertEqual(missing,0)
        self.assertEqual(profile.loc["x","Unique"],3)
        self.assertGreater(mb,0)

    def test_rare_class_in_sample(self):
        y=np.r_[np.zeros(999),1]
        idx=sample_positions(y,100,stratify=True)
        self.assertEqual(len(idx),100)
        self.assertEqual(len(np.unique(idx)),100)
        self.assertEqual(len(np.unique(y[idx])),2)


if __name__=="__main__":
    unittest.main()
