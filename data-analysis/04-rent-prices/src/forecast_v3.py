import argparse
from pathlib import Path
import pandas as pd
import joblib

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    from cold_inference import apply
    d=pd.read_csv(args.input)
    state=joblib.load(Path(__file__).with_name('model_v3.joblib'))
    output=d[['listing_id']].copy()
    output['price']=apply(d,state)
    output.to_csv(args.output,index=False,mode='x')
