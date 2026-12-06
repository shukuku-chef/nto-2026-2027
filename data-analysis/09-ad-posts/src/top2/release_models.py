"""Shared release inference for independently fitted optional ensembles."""
from pathlib import Path
import numpy as np
import pandas as pd
from ad9 import old,numeric,text_matrix,fit_extra,combine
from channel_style import matrices,build as fit_style,predict_style
from local_language import build as fit_lang,predict as predict_lang
from signatures import keys,build as fit_sig,predict as predict_sig
from time_prior import fit as fit_prior,offsets,adjust

def cal_score(base,prior,frame,option):
    if option=='no_time':return base
    sym,_=offsets(prior,frame);past,_=offsets(prior,frame,past_only=True)
    if option=='conservative':return adjust(base,.65*past+.35*sym,.20)
    if option=='past_only':return adjust(base,past,.34)
    return adjust(base,sym,.34)
def assemble(stack,sty,ln,sg,prior,frame,config):
    known=frame.channel.isin(prior['series']).to_numpy().astype(float)
    base=(1-.33*known)*stack+.33*known*sty
    if config['language']:base=(1-.20*known)*base+.20*known*ln
    if config['signatures']:base=(1-.15*known)*base+.15*known*sg
    return base,cal_score(base,prior,frame,config['calendar'])
def train(at,q,config):
    z=numeric(at);raw=matrices(at)
    state=dict(config=config,old=old.fit(at,q),extra=fit_extra(text_matrix(at),z,at.channel.to_numpy(),
              at.is_ad.to_numpy(),old.norm(at).to_numpy()),style=fit_style(at,raw,z),prior=fit_prior(at))
    if config['language']:state['language']=fit_lang(raw,z,at)
    if config['signatures']:state['signatures']=fit_sig(np.asarray([keys(s) for s in at.text.fillna('')],dtype=object),z,at)
    return state
def predict(state,q):
    _,campaign=old.predict(state['old'],q)
    z=numeric(q);raw=matrices(q)
    stack,_=combine(state['extra'],text_matrix(q),z,q.channel.to_numpy(),campaign)
    sty=predict_style(state['style'],raw,z,q)
    ln=predict_lang(state['language'],raw,z,q) if state['config']['language'] else None
    sg=predict_sig(state['signatures'],np.asarray([keys(s) for s in q.text.fillna('')],dtype=object),z,q) if state['config']['signatures'] else None
    return assemble(stack,sty,ln,sg,state['prior'],q,state['config'])[1]
