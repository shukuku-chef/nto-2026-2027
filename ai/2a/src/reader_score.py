"""Measure how well an offline Russian text-to-text model can generate a disputed fact from its post."""
from pathlib import Path
from difflib import SequenceMatcher
import gc
import json
import os
import re
import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig,AutoTokenizer,T5ForConditionalGeneration
from compact import restore
from transfer_edits import spans
import finetune as ft

root=Path(__file__).resolve().parent
weights=root/'reader-weights'
device='cuda' if torch.cuda.is_available() else 'cpu'
def initialize():
    cfg=AutoConfig.from_pretrained(weights,local_files_only=True)
    # The published checkpoint stores distinct input and output embeddings.
    # Some Transformers versions override the legacy JSON option while loading config.
    tied=json.loads((weights/'config.json').read_text()).get('tie_word_embeddings',True)
    cfg.tie_word_embeddings=tied
    with torch.device('meta'):
        net=T5ForConditionalGeneration(cfg)
    if not tied and net.lm_head.weight is net.shared.weight:
        net.lm_head.weight=torch.nn.Parameter(torch.empty_like(net.shared.weight))
    net.config.tie_word_embeddings=tied
    state=restore(weights/'reader-int4.safetensors')
    shared=next((state[k] for k in ['shared.weight','encoder.embed_tokens.weight','decoder.embed_tokens.weight'] if k in state),None)
    if shared is not None:
        for k in ['shared.weight','encoder.embed_tokens.weight','decoder.embed_tokens.weight']:state.setdefault(k,shared)
    missing,extra=net.load_state_dict(state,strict=False,assign=True)
    assert not missing and not extra,(missing,extra)
    assert not any(x.is_meta for x in net.buffers()),'Uninitialized T5 buffer'
    del state;gc.collect()
    return net.eval().to(device)
def normalize(text):return re.sub('⟦[^⟧]+⟧','объект',text)
def prompts(frame):
    docs=[];refs={}
    for post,g in frame.groupby('text',sort=False):
        components={i:spans(s) for i,s in g.claim.items()}
        forms={i:[p[0] for p in parts] for i,parts in components.items()}
        sentences=[s for s in re.split(r'(?<=[.!?])\s+|\n+',post) if s.strip()] or [post]
        for i,c in g.claim.items():
            a=forms[i];other=max((v for j,v in forms.items() if j!=i),key=lambda v:SequenceMatcher(None,a,v,autojunk=False).ratio(),default=[])
            matcher=SequenceMatcher(None,a,other,autojunk=False)
            edits=[];mask=c
            if matcher.ratio()>.46:
                for op,l,h,k,z in reversed(matcher.get_opcodes()):
                    if op=='equal':continue
                    if h>l:
                        left,right=components[i][l][1],components[i][h-1][2]
                        edits.insert(0,c[left:right])
                    else:left=right=components[i][l][1] if l<len(a) else len(c)
                    mask=mask[:left]+' ___ '+mask[right:]
            stem=ft.stem(c)
            top=sorted(range(len(sentences)),key=lambda k:len(stem&ft.stem(sentences[k])),reverse=True)[:3]
            source=normalize(' '.join(sentences[k] for k in sorted(top)))
            claim=normalize(c);mask=normalize(mask);phrase=normalize(' / '.join(edits))
            ref=[]
            for question,answer in [
                ('paraphrase | '+source,claim),('headline | '+source,claim),('fill | '+mask,claim),
                ('comprehend | '+source+' Вопрос: чем заполнить пропуск в предложении «'+mask+'»?',phrase or claim),
                *[('comprehend | '+source+' Вопрос: верно ли утверждение «'+claim+'»?',s) for s in ['Да','Нет','Об этом не сказано']]]:
                ref.append(len(docs));docs.append((question,answer,phrase))
            refs[i]=ref
    return docs,refs
def main():
    torch.set_num_threads(2);ft.seed(42)
    train,test=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
    docs,refs=prompts(pd.concat([train,test],ignore_index=True))
    tok=AutoTokenizer.from_pretrained(weights,local_files_only=True)
    net=initialize()
    def encode(seq,limit):return tok(seq,max_length=limit,truncation=True,add_special_tokens=True,verbose=False)['input_ids']
    enc=encode([d[0] for d in docs],240);targets=encode([d[1] for d in docs],88)
    focus={}
    for phrase in {d[2] for d in docs}:
        focus[phrase]=set(tok.encode(phrase,add_special_tokens=False)) if phrase else set()
    order=np.argsort([len(a)+len(b) for a,b in zip(enc,targets)],kind='stable')
    out=np.empty((len(docs),9),dtype='f')
    with torch.inference_mode():
        for lo in range(0,len(order),12):
            ix=order[lo:lo+12]
            src=tok.pad({'input_ids':[enc[i] for i in ix]},return_tensors='pt').to(device)
            dst=tok.pad({'input_ids':[targets[i] for i in ix]},return_tensors='pt').to(device)
            labels=dst.input_ids.masked_fill(~dst.attention_mask.bool(),-100)
            dec=net._shift_right(labels)
            def compute(amp):
                with torch.autocast(device,enabled=amp):logits=net(**src,decoder_input_ids=dec,use_cache=False).logits
                return logits.float().log_softmax(-1).gather(-1,dst.input_ids.unsqueeze(-1)).squeeze(-1)
            scores=compute(device=='cuda' and os.getenv('NTO_READER_FLOAT32','1')=='0')
            if not torch.isfinite(scores).all():scores=compute(False)
            if not torch.isfinite(scores).all():raise ArithmeticError('Nonfinite reader probabilities')
            scores=scores.cpu().numpy()
            for j,i in enumerate(ix):
                ids=targets[i][:-1] or targets[i];v=scores[j,:len(ids)]
                active=np.array([q in focus[docs[i][2]] for q in ids],dtype=bool)
                marked=v[active] if active.any() else v
                out[i]=[v.mean(),v.min(),np.quantile(v,.2),v.sum()/max(1,len(v))**.7,v[0],marked.mean(),marked.min(),active.sum(),len(v)]
            if lo%6000==0:print('reader scores',lo,len(order),flush=True)
    np.save(root/os.getenv('NTO_READER_FEATURES','reader-features.npy'),np.vstack([out[refs[i]].flatten() for i in range(len(refs))]))
    print('reader features finished',len(refs),flush=True)
if __name__=='__main__':main()
