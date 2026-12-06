"""Count train posts with divergent marking among highly similar long texts."""
from pathlib import Path
import json,re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from pu import ROOT,ADMIN,URL

def simplify(text):
    s=URL.sub(' ',ADMIN.sub(' ',str(text).lower().replace('ё','е')))
    s=re.sub(r'\d+', ' ',s)
    return ' '.join(re.findall(r'[а-яa-z]{2,}',s))

def main():
    a=pd.read_csv(ROOT/'data/9/train.csv')
    normalized=a.text.map(simplify)
    use=normalized.str.split().str.len()>=20
    a=a.loc[use].reset_index(drop=True)
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=1,dtype=np.float32,sublinear_tf=True)
    x=vec.fit_transform(normalized[use])
    pos=np.flatnonzero(a.is_ad.to_numpy()==1)
    neg=np.flatnonzero(a.is_ad.to_numpy()==0)
    channels=a.channel.to_numpy()
    same=[];cross=[]
    for group in np.array_split(neg,20):
        similarity=(x[group]@x[pos].T).toarray()
        same.extend(similarity.max(1))
        similarity[channels[group,None]==channels[pos][None,:]]=0
        cross.extend(similarity.max(1))
    result={'min_tokens':20,'negatives':len(neg),'positives':len(pos),'counts':{}}
    for threshold in [.80,.90,.95,.99]:
        result['counts'][str(threshold)]={'all':int((np.asarray(same)>=threshold).sum()),'different_channels':int((np.asarray(cross)>=threshold).sum())}
    (Path(__file__).parent/'train_duplicate_audit.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':main()
