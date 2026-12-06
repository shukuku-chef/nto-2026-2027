"""Find semantically matching passages and compare evidence for the disputed phrases under a compact E5 encoder."""
from argparse import ArgumentParser
from difflib import SequenceMatcher
from pathlib import Path
import gc,os,re,shutil,zipfile
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file,save_file
from transformers import AutoConfig,AutoModel,AutoTokenizer
from compact import restore
from transfer_edits import spans
import finetune as ft

root=Path(__file__).resolve().parent
weights=root/'e5-weights'
def pack():
    source=root.parent/'2b'/'e5-fp16'  # Previously downloaded public initialization.
    weights.mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    train=pd.read_csv(root/'data/train.csv')
    docs=list(dict.fromkeys([*train.text,*train.claim,'query: passage:']))
    keep=set(range(8000))|set(tok.all_special_ids)
    for i in range(0,len(docs),128):
        for row in tok(docs[i:i+128],add_special_tokens=False,verbose=False)['input_ids']:keep.update(row)
    state=load_file(str(source/'model.safetensors'));out={}
    for name in list(state):
        tensor=state.pop(name)
        if tensor.ndim!=2 or tensor.shape[1]%64:
            out[name]=tensor;continue
        embed=name.endswith('word_embeddings.weight')
        codes=[];scales=[]
        if embed:
            idx=torch.tensor(sorted(i for i in keep if i<len(tensor)))
            hot=torch.zeros(len(tensor),dtype=torch.bool);hot[idx]=True;signs=[];means=[]
        for lo in range(0,len(tensor),256):
            chunk=tensor[lo:lo+256]
            if embed:
                h=hot[lo:lo+len(chunk)];cold=chunk[~h].float()
                b=(cold>0).to(torch.uint8).reshape(len(cold),tensor.shape[1]//8,8)
                signs.append(sum(b[:,:,j]<<j for j in range(8)));means.append(cold.abs().mean(1).half())
                chunk=chunk[h]
            if not len(chunk):continue
            g=chunk.float().reshape(-1,64);scale=g.abs().amax(1,keepdim=True).clamp_min(1e-8)/7
            q=((g/scale).round().clamp(-7,7)+8).to(torch.uint8)
            codes.append(((q[:,::2]<<4)|q[:,1::2]).reshape(len(chunk),-1));scales.append(scale.reshape(len(chunk),-1).half())
        out[name]=torch.cat(codes);out[name+'.scale4']=torch.cat(scales)
        if embed:
            out['_retained_token_ids']=idx.int();out['_vocab_size_and_unk']=torch.tensor([len(tensor),tok.unk_token_id])
            out['_cold_embeddings']=torch.cat(signs);out['_cold_means']=torch.cat(means)
    save_file(out,str(weights/'e5-int4.safetensors'))
    for p in source.glob('*.json'):shutil.copy2(p,weights/p.name)
    with zipfile.ZipFile(root/'e5-offline.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in weights.iterdir():z.write(p,'e5-weights/'+p.name)
    print('E5 archive bytes',(root/'e5-offline.zip').stat().st_size,'vocab kept',len(keep),flush=True)

def initialize():
    cfg=AutoConfig.from_pretrained(weights,local_files_only=True)
    net=AutoModel.from_config(cfg)
    state=restore(weights/'e5-int4.safetensors')
    missing,extra=net.load_state_dict(state,strict=False)
    assert not missing and all(k.endswith(('position_ids','token_type_ids')) for k in extra),(missing,extra)
    del state;gc.collect()
    return net

def extract():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and 'NTO_E5_FRACTION' in os.environ:torch.cuda.set_per_process_memory_fraction(float(os.environ['NTO_E5_FRACTION']))
    net=initialize().to(device).eval()
    if device=='cuda':net.half()
    tok=AutoTokenizer.from_pretrained(weights,local_files_only=True)
    frame=pd.concat([pd.read_csv(root/'data'/f'{s}.csv') for s in ['train','test']],ignore_index=True)
    vocab={};refs={}
    def ix(s):
        if s not in vocab:vocab[s]=len(vocab)
        return vocab[s]
    for post,g in frame.groupby('text',sort=False):
        sentences=[s.strip() for s in re.split(r'(?<=[.!?;])\s+|\n+',post) if s.strip()] or [post]
        if len(sentences)>40:
            sentences=[' '.join(sentences[i:i+3]) for i in range(0,len(sentences),3)]
        passages=[ix('passage: '+ft.norm(s)) for s in [post]+sentences+[' '.join(sentences[k:k+2]) for k in range(len(sentences)-1)]]
        parts={i:spans(c) for i,c in g.claim.items()}
        ws={i:[w[0] for w in parts[i]] for i in parts}
        for i,claim in g.claim.items():
            a=ws[i];j=max((k for k in g.index if k!=i),key=lambda k:SequenceMatcher(None,a,ws[k],autojunk=False).ratio(),default=None)
            b=ws[j] if j is not None else []
            match=SequenceMatcher(None,a,b,autojunk=False);own=[];other=[];context=[];blank=[]
            for op,l,h,k,z in match.get_opcodes():
                if op=='equal':blank.extend(a[l:h])
                else:
                    own.extend(a[l:h]);other.extend(b[k:z]);context.extend(a[max(0,l-4):min(len(a),h+4)]);blank.append('...')
            if match.ratio()<.43:own=[];other=[];context=[];blank=a
            queries=[claim,' '.join(blank),' '.join(own),' '.join(other),' '.join(context)]
            q=[ix('query: '+ft.norm(s or claim)) for s in queries]
            refs[i]=passages,q
    texts=list(vocab);enc=tok(texts,add_special_tokens=True,truncation=True,max_length=256,verbose=False)
    order=np.argsort([len(v) for v in enc['input_ids']],kind='stable')
    vec=np.zeros((len(texts),384),dtype='f')
    with torch.inference_mode():
        for lo in range(0,len(order),24):
            ids=order[lo:lo+24];x=tok.pad([{k:v[i] for k,v in enc.items()} for i in ids],return_tensors='pt',pad_to_multiple_of=8).to(device)
            h=net(**x).last_hidden_state.float();mask=x.attention_mask[:,:,None]
            v=(h*mask).sum(1)/mask.sum(1).clamp_min(1)
            vec[ids]=torch.nn.functional.normalize(v,dim=1).cpu().numpy()
            if lo%3600==0:print('E5 texts',lo,len(order),flush=True)
    out=[]
    for i in frame.index:
        passages,q=refs[i];sim=vec[q]@vec[passages].T
        overall=sim[0,1:];anchor=sim[1,1:];target=1+np.argmax(anchor)
        stats=[sim[:,0],sim[:,1:].max(1),sim[:,1:].mean(1),sim[:,target],sim[:,1+np.argmax(overall)]]
        gap=sim[2,1:]-sim[3,1:]
        stats.append(np.array([gap.min(),gap.mean(),gap.max(),gap[target-1],np.dot(softmax_np(20*anchor),gap),len(passages)]))
        out.append(np.concatenate(stats))
    np.save(root/'e5-features.npy',np.asarray(out))
    print('E5 features complete',np.shape(out),flush=True)
def softmax_np(a):
    z=np.exp(a-np.max(a));return z/z.sum()
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=['pack','infer']);args=p.parse_args()
    torch.set_num_threads(2);ft.seed(42)
    (pack if args.mode=='pack' else extract)()
