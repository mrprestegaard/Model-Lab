import unittest
from engine import demo, train
class EngineTests(unittest.TestCase):
    def test_tasks(self):
        for task in ['Classification','Regression']:
            df=demo(task); metrics,models,X,y,enc=train(df,'target',list(df.columns[:-1]),task)
            self.assertEqual(len(metrics),2)
            for model in models.values(): self.assertEqual(len(model.predict(X)),len(y))
    def test_unseen_category(self):
        df=demo('Regression'); df['group']=['a','b']*(len(df)//2)
        _,models,X,_,_=train(df,'target',['age','group'],'Regression'); X=X.copy(); X['group']='new'
        for model in models.values(): self.assertEqual(len(model.predict(X)),len(X))
if __name__=='__main__': unittest.main()
