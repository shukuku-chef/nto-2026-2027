"""Combine the independent hierarchical language model using fixed weights; audit fresh folds."""
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score
from ad9 import old,D,numeric
from channel_style import matrices,predict_style
from local_language import build,predict as lex_predict
from final9 import choices
from style_run import splits
from stress import stress_splits,thin
from time_prior import offsets,adjust,fit
from ad9 import combine,text_matrix

def apply(base,lang,prior,q,cal):
    known=q.channel.isin(prior['series']).to_numpy().astype(float)
    # This branch needs class-conditional vocabulary for the actual channel.
    enhanced=(1-.20*known)*base+.20*known*lang
    if cal=='no_time':return enhanced
    if cal=='conservative':
        s,_=offsets(prior,q);p,_=offsets(prior,q,past_only=True)
        return adjust(enhanced,.65*p+.35*s,.20)
    if cal=='past_only':return adjust(enhanced,offsets(prior,q,past_only=True)[0])
    return adjust(enhanced,offsets(prior,q)[0])
def evaluate():
    a=pd.read_csv(old.ROOT/'data/9/train.csv');folds=splits(a)
    for k,f in stress_splits(a).items():folds[k]=[f]
    final=(D/'final_selection.json')
    cal=json.loads(final.read_text())['choice'] if final.exists() else 'conservative'
    out={}
    for mode,samples in folds.items():
        rows=[]
        for i,(tr,va) in enumerate(samples):
            base=D/f'oof_{mode}_{i}.csv';pf=D/f'language_{mode}_{i}.npz'
            if not (base.exists() and pf.exists()):continue
            q=a.iloc[va];at=a.iloc[tr] if mode!='thinned' else thin(a.iloc[tr])
            data=pd.read_csv(base);z=np.load(pf);assert np.array_equal(q.id,z['id']) and np.array_equal(q.id,data.id)
            pr=fit(at);l=z['pred'];selected=apply(data.no_time.to_numpy(),l,pr,q,cal)
            plain=apply(data.no_time.to_numpy(),l,pr,q,'no_time')
            data['language']=l;data['language_no_time']=plain;data['language_selected']=selected
            data.to_csv(D/f'paired_{mode}_{i}.csv',index=False)
            options={'selected':data[cal],'language_selected':selected,'no_time':data.no_time,'language_no_time':plain}
            row={}
            for name,mask in [('all',np.ones(len(q),bool)),('text',data.unique_text.to_numpy(bool)),('campaign',data.unique_campaign.to_numpy(bool))]:
                row[name]={k:roc_auc_score(data.label.to_numpy()[mask],np.asarray(v)[mask]) for k,v in options.items()}
            rows.append(row)
        if rows:out[mode]=rows
    (D/'language_effect.json').write_text(json.dumps(out,indent=2))
    return cal,out

def predict(state,q):
    model=state['base'];raw=matrices(q);z=numeric(q);_,campaign=old.predict(model['old'],q)
    stack,_=combine(model['extra'],text_matrix(q),z,q.channel.to_numpy(),campaign)
    sty=predict_style(model['style'],raw,z,q)
    base=choices(stack,sty,model['prior'],q)['no_time']
    return apply(base,lex_predict(state['language'],raw,z,q),model['prior'],q,model['choice'])
def main():
    import sys
    cal,out=evaluate()
    def g(mode,mask='text'):
        return np.mean([r[mask]['language_selected']-r[mask]['selected'] for r in out[mode]])
    print(cal,{k:g(k) for k in out},flush=True)
    if '--fit' not in sys.argv:return
    assert len(out)==10
    accept=g('original')>=.0005 and g('random_fresh')>0 and g('thinned')>0 and g('time')>=-.0003 and all(g(k,'campaign')>=-.001 for k in ['random_fresh','thinned','past_only_gap14','symmetric_gap14'])
    if accept:
        a=pd.read_csv(old.ROOT/'data/9/train.csv');q=pd.read_csv(old.ROOT/'data/9/test.csv')
        lm=build(matrices(a),numeric(a),a)
        state={'base':joblib.load(D/'9_final.joblib'),'language':lm}
        pred=predict(state,q)
        joblib.dump(state,D/'9_language.joblib',compress=3);del state
        replay=predict(joblib.load(D/'9_language.joblib'),q);assert np.allclose(pred,replay,atol=1.e-12)
        pd.DataFrame({'id':q.id,'is_ad':pred}).to_csv(D/'9_language.csv',index=False)
    (D/'language_selection.json').write_text(json.dumps(dict(accepted=bool(accept),base=cal),indent=2))
if __name__=='__main__':main()
