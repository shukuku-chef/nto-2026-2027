"""Apply the locally selected model to one whole CSV; no training or network access."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('task',type=int,choices=[9,10])
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    folder=Path(__file__).resolve().parent
    if args.task==9:
        from ad_campaign import predict
        target='is_ad'
    else:
        from topic_select import predict
        target='topic'
    model=joblib.load(folder/f'{args.task}_model.joblib')
    frame=pd.read_csv(args.input)
    values=predict(model,frame)
    if args.task==9:values=values[1]
    result=frame[['id']].copy()
    assert result.id.is_unique
    result[target]=values
    result.to_csv(args.output,index=False)
if __name__=='__main__':main()
