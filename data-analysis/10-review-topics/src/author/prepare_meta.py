"""Package numeric features derived earlier from official AD data for private Kaggle compute."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from reviews_stack import inputs,features,CACHE,load

if __name__=='__main__':
    out=Path(__file__).with_name('kaggle_meta_data');out.mkdir(exist_ok=True)
    tr,te,_=inputs(10);frame=pd.concat([tr,te])
    x,_=features(frame)
    blocks=np.stack([x[:,:6],load('k_q8e1'),load('k_ya1'),load('k_tl1'),load('k_ya2'),load('k_tl2'),load('l_q4b1'),x[:,42:48],load('k_q4bk'),load('k_q4bc')],axis=1)
    emb=np.load(CACHE/'emb_bgem3.npy')
    np.savez_compressed(out/'ad_features.npz',expert=blocks.astype('float32'),emb=emb.astype('float16'),ids=frame.id.to_numpy())
    (out/'dataset-metadata.json').write_text(json.dumps({'id':'shukuku/datanto-ad-private-oof','title':'Datanto AD Private OOF','licenses':[{'name':'other'}]}))
