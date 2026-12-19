import unittest
import numpy as np
from engine import demo, train, make_models


class EngineTests(unittest.TestCase):
    def test_tasks(self):
        for task in ["Classification", "Regression"]:
            with self.subTest(task=task):
                df=demo(task)
                metrics,models,X,y,enc,detail=train(df,"target",list(df.columns[:-1]),task,
                                                   folds=3,return_details=True)
                self.assertEqual(set(models),set(make_models(task,42)))
                self.assertEqual(len(metrics),len(models))
                self.assertTrue(metrics["CV mean"].notna().all())
                self.assertTrue(set(X.index).isdisjoint(detail["X_train"].index))
                self.assertEqual(set(X.index)|set(detail["X_train"].index),set(df.index))
                for name, model in models.items():
                    self.assertEqual(len(model.predict(X)),len(y))
                    self.assertEqual(len(detail["fold_scores"][name]),3)
                    self.assertAlmostEqual(
                        metrics.loc[metrics.Model==name,"CV mean"].iloc[0],
                        detail["fold_scores"][name].mean())
                    if enc is not None:
                        np.testing.assert_allclose(model.predict_proba(X).sum(axis=1),1)
    def test_unseen_category(self):
        df=demo("Regression")
        df["group"]=["a","b"]*(len(df)//2)
        _,models,X,_,_=train(df,"target",["age","group"],"Regression",folds=0)
        X=X.copy()
        X["group"]="new"
        for model in models.values():
            self.assertEqual(len(model.predict(X)),len(X))

    def test_cv_optional(self):
        df=demo("Regression")
        metrics,models,X,y,enc,detail=train(df,"target",["age","bmi"],"Regression",folds=0,return_details=True)
        self.assertEqual(detail["folds"],0)
        self.assertTrue(metrics["CV mean"].isna().all())

if __name__=="__main__":
    unittest.main()
