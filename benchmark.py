"""Synthetic scalability benchmark. Run locally: python benchmark.py --rows 200000 --mode 'Full Dataset'."""
import argparse
import json
import platform
import resource
import sys
from time import perf_counter
import numpy as np
import pandas as pd
from engine import train
from performance import MODE_LIMITS, memory_mb


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--rows",type=int,default=200000,choices=[10000,50000,100000,200000])
    parser.add_argument("--mode",choices=MODE_LIMITS,default="Balanced")
    parser.add_argument("--task",choices=["Classification","Regression"],default="Classification")
    args=parser.parse_args()
    rng=np.random.default_rng(42)
    n=args.rows
    data=rng.normal(size=(n,8))
    df=pd.DataFrame(data,columns=[f"x{i}" for i in range(8)])
    df["group"]=rng.choice(["A","B","C","D"],n)
    response=data[:,0]-.5*data[:,1]+.3*data[:,2]+rng.normal(size=n)
    df["target"]=(response>0).astype(int) if args.task=="Classification" else response
    selected=(["Dummy (prior)","Logistic Regression","Histogram Gradient Boosting"]
              if args.task=="Classification" else ["Dummy (mean)","Ridge Regression","Histogram Gradient Boosting"])
    start=perf_counter()
    metrics,_,_,_,_,d=train(df,"target",list(df.columns[:-1]),args.task,folds=0,
                           selected_models=selected,max_train_rows=MODE_LIMITS[args.mode],return_details=True)
    seconds=perf_counter()-start
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes.
    rss_mb=rss/(1024**2 if platform.system()=="Darwin" else 1024)
    print(json.dumps({"rows":n,"mode":args.mode,"task":args.task,"train_rows":d["training_rows"],
                      "holdout_rows":d["holdout_rows"],"seconds":round(seconds,3),
                      "peak_process_rss_mib":round(rss_mb,1),"dataframe_mib":round(memory_mb(df),1),
                      "models":metrics[["Model",d["primary"],"Fit time (s)"]].to_dict("records"),
                      "python":sys.version.split()[0]}))
    if len(metrics)!=len(selected):
        raise RuntimeError(f"Not all benchmark models completed: {d['errors']}")


if __name__=="__main__":
    main()
