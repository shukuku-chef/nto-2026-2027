"""Generate or replay a local challenger without changing the prior task directory."""
from graph import *
import joblib
def base_scores(frame):
    sys.path.insert(0,str(cache)); sys.path.insert(0,str(root/'work/C/10'))
    from sentence import base_scores as original
    from topic_pair import predict as pair_predict
    state=joblib.load(cache/'10_model.joblib')
    return .65*original(state['baseline'],frame)+.35*pair_predict(state['pairs'],frame)
def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=['phrase','discourse','graph'])
    parser.add_argument('weight',type=float)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--fit',action='store_true')
    ns=parser.parse_args()
    import importlib
    module=importlib.import_module(ns.model)
    modelpath=here/f'model_{ns.model}.joblib'
    if ns.fit:
        a=pd.read_csv(root/'data/10/train.csv')
        state=module.fit(a)
        joblib.dump(state,modelpath,compress=3)
    b=pd.read_csv(ns.input)
    state=joblib.load(modelpath)
    additive=module.predict(state,b)
    base=base_scores(b)
    pred=((1-ns.weight)*base+ns.weight*additive).argmax(1)
    pd.DataFrame({'id':b.id,'topic':pred}).to_csv(ns.output,index=False)
if __name__=='__main__':main()
