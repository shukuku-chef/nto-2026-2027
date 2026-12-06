"""Run the preserved official network and the fitted product-prior table."""
import sys
from pathlib import Path
import json
import pandas as pd
import numpy as np

def predict(rows,scores,config):
    probs=np.array([config['counts'].get(product,[0]*10) for product in rows['product']])
    errors=np.abs(scores-rows.score.to_numpy()[:,None])
    valid=errors<=config['rounding_tolerance']
    return np.where(valid.any(1),np.argmax(np.where(valid,probs+1,0),axis=1),errors.argmin(1))
if __name__=='__main__':
    from solve import invert
    frame=pd.read_csv(sys.argv[1])
    config=json.loads(Path(__file__).with_name('model_config.json').read_text())
    p=predict(frame,invert(frame),config)
    pd.DataFrame({'id':frame.id,'issue_code':p}).to_csv(sys.argv[2],index=False)
