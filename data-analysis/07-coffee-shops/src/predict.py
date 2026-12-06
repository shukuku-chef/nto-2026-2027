"""Use the preserved store-by-weekday forecasts with the opening calendar."""
import json
from pathlib import Path
import sys
import pandas as pd

def forecast(template,m):
    output=template.copy()
    values=[]
    for key in output.key:
        store,day=key.split('_')
        date=pd.Timestamp(day)
        value=m['levels'][store][date.dayofweek] if day>=m['open_dates'][store] else 0.
        values.append(value)
    output['revenue']=pd.Series(values).round(2)
    return output
if __name__=='__main__':
    m=json.loads(Path(__file__).with_name('model.json').read_text())
    forecast(pd.read_csv(sys.argv[1]),m).to_csv(sys.argv[2],index=False)
