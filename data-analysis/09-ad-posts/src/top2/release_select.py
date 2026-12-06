"""Apply the predeclared tests and export paired validation predictions."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from ad9 import old,D
from style_run import splits
from stress import stress_splits,thin
from time_prior import fit,offsets
from final9 import select
from release_models import assemble
from uncertainty import auc_engine

def get_folds(a):
    f=splits(a)
    for k,index in stress_splits(a).items():f[k]=[index]
    return f
def compare():
    a=pd.read_csv(old.ROOT/'data/9/train.csv')
    folds=get_folds(a)
    cal=select(json.loads((D/'final_cv.json').read_text()))
    results={};dump={}
    for mode,samples in folds.items():
        rows=[]
        for i,(tr,va) in enumerate(samples):
            if not (D/f'language_{mode}_{i}.npz').exists() or not (D/f'sig_{mode}_{i}.npz').exists():continue
            base=pd.read_csv(D/f'oof_{mode}_{i}.csv')
            raw=D/f'{mode}_{i}.npz';sf=D/f'style_{mode}_{i}.npz'
            if raw.exists() and sf.exists():sty=np.load(sf)['pred']
            else:sty=np.load(D/f'stress_{mode}.npz')['style']
            ln=np.load(D/f'language_{mode}_{i}.npz')['pred'];sg=np.load(D/f'sig_{mode}_{i}.npz')['pred']
            q=a.iloc[va];at=a.iloc[tr] if mode!='thinned' else thin(a.iloc[tr]);prior=fit(at)
            assert np.array_equal(q.id,base.id)
            df=base[['id','label','channel','date','unique_text','unique_campaign','v2','campaign','stack']].copy()
            df['style_rank']=sty;df['language_rank']=ln;df['signature_rank']=sg
            df['past_offset']=offsets(prior,q,past_only=True)[0];df['symmetric_offset']=offsets(prior,q)[0]
            df['known_channel']=q.channel.isin(prior['series']).astype(int).to_numpy()
            masks={'all':np.ones(len(q),bool),'text':df.unique_text.to_numpy(bool),'campaign':df.unique_campaign.to_numpy(bool)}
            row={k:{} for k in masks};options=['base','language','signature','both']
            for name in options:
                config={'calendar':cal,'language':name in ['language','both'],'signatures':name in ['signature','both']}
                plain,p=assemble(base['stack'].to_numpy(),sty,ln,sg,prior,q,config)
                df[name]=p;df['plain_'+name]=plain
            for mask,keep in masks.items():
                for col in ['v2','campaign','stack']+options+['plain_'+n for n in options]:
                    row[mask][col]=roc_auc_score(df.label.to_numpy()[keep],df[col].to_numpy()[keep])
            rows.append(row);dump[mode,i]=df
        if rows:results[mode]=rows
    (D/'release_cv.json').write_text(json.dumps(results,indent=2))
    if any(len(results.get(k,[]))!=len(f) for k,f in folds.items()):return None
    def admissible(name,base):
        def g(k,mask):
            return np.mean([r[mask][name]-r[mask][base] for r in results[k]])
        return (g('original','text')>=.0005 and g('random_fresh','text')>0 and g('thinned','text')>0
                and g('time','text')>=-.0003 and all(g(k,'campaign')>=-.001 for k in ['random_fresh','thinned','past_only_gap14','symmetric_gap14']))
    language=admissible('language','base')
    base='language' if language else 'base'
    next_='both' if language else 'signature'
    signature=admissible(next_,base)
    chosen=next_ if signature else base
    cfg=dict(calendar=cal,language=bool(language),signatures=bool(signature),name=chosen)
    release_file=D/'release.json'
    if release_file.exists():
        previous=json.loads(release_file.read_text())
        if all(previous.get(k)==v for k,v in cfg.items()) and previous.get('expected_csv_sha256'):
            cfg['expected_csv_sha256']=previous['expected_csv_sha256']
    (D/'release.json').write_text(json.dumps(cfg,indent=2))
    for (mode,i),df in dump.items():
        df['release']=df[chosen];df.to_csv(D/f'release_oof_{mode}_{i}.csv',index=False)
    return cfg
def bootstrap(seed=91273,draws=2000):
    frames=[pd.read_csv(D/f'release_oof_original_{i}.csv') for i in range(3)]
    channels=sorted(set().union(*[set(f.channel) for f in frames])); mapping={c:i for i,c in enumerate(channels)}
    labels=['v2','campaign','base','release']
    engines=[]
    for f in frames:
        f['channel_code']=f.channel.map(mapping)
        engines.append([auc_engine(f,k) for k in labels])
    rng=np.random.default_rng(seed);result=[]
    for _ in range(draws):
        w=rng.multinomial(len(channels),np.full(len(channels),1/len(channels)))
        result.append(np.mean([[f(w) for f in v] for v in engines],axis=0))
    arr=np.array(result);delta={}
    for k in labels[:-1]:
        d=arr[:,-1]-arr[:,labels.index(k)]
        delta[k]=dict(auc_quantiles=np.quantile(d,[.025,.5,.975]).tolist(),positive_fraction=float(np.mean(d>0)),
                      gain_2_95_fraction=float(np.mean(d>2.95*.55/100)) if k=='v2' else None)
    (D/'release_bootstrap.json').write_text(json.dumps(dict(seed=seed,draws=draws,channels=len(channels),delta=delta),indent=2))
if __name__=='__main__':
    cfg=compare()
    print(cfg,flush=True)
    if cfg:bootstrap()
