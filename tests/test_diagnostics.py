import unittest
import numpy as np
import pandas as pd
from engine import train
from diagnostics import residual_summary, class_probability_summary, ols_inference


class DiagnosticsTests(unittest.TestCase):
    def test_residuals(self):
        s=residual_summary([1,2,4],[1,1,5])
        np.testing.assert_allclose(s["residuals"],[0,1,-1])
        self.assertEqual(s["Shapiro n"],3)
    def test_probability(self):
        s=class_probability_summary([0,1,0,1],[.1,.9,.2,.8],1)
        self.assertAlmostEqual(s["ROC-AUC"],1)
        self.assertAlmostEqual(s["Brier score"],.025)
    def test_ols(self):
        r=np.random.default_rng(7)
        x=r.normal(size=160)
        data=pd.DataFrame({"x":x,"z":r.normal(size=160),"target":4+2*x+r.normal(0,.7,size=160)})
        _,models,_,_,_,d=train(data,"target",["x","z"],"Regression",folds=0,return_details=True)
        s=ols_inference(models["Ordinary Least Squares"],d["X_train"],d["y_train"])
        self.assertEqual(s["df_resid"],len(d["y_train"])-3)
        self.assertTrue((s["coefficients"]["p-value"].between(0,1)).all())
        self.assertGreater(s["coefficients"].loc[1,"Coefficient"],1)
        self.assertTrue((s["vif"]["VIF"]>=1-1e-10).all())
        self.assertTrue(np.isfinite(s["cook"]).all())
        self.assertTrue(0<=s["bp_p"]<=1)
    def test_rank_deficiency(self):
        r=np.random.default_rng(2)
        x=r.normal(size=60)
        data=pd.DataFrame({"x":x,"duplicate":x,"target":x+r.normal(size=60)})
        _,models,_,_,_,d=train(data,"target",["x","duplicate"],"Regression",folds=0,return_details=True)
        with self.assertRaisesRegex(ValueError,"rank deficient"):
            ols_inference(models["Ordinary Least Squares"],d["X_train"],d["y_train"])

if __name__=="__main__":
    unittest.main()
