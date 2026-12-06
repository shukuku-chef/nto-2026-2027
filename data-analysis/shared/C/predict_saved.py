"""Apply one archived model to a whole input CSV without fitting it."""
import argparse
from pathlib import Path
import sys
import joblib
import pandas as pd

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['5','9','10'])
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--version',default='v2')
    args=parser.parse_args()
    folder=Path(__file__).resolve().parent/args.task
    sys.path.insert(0,str(folder))
    from snapshot import predict
    model=joblib.load(folder/'model'/f'{args.version}.joblib')
    frame=pd.read_csv(args.input)
    assert frame.id.is_unique
    result=frame[['id']].copy()
    result[{'5':'fake','9':'is_ad','10':'topic'}[args.task]]=predict(model,frame)
    result.to_csv(args.output,index=False)
if __name__=='__main__':main()
