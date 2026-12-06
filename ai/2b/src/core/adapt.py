"""Supervised archive QA with low-rank adapters on frozen local Qwen weights."""
import argparse,json,os,random,re,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from peft import LoraConfig,get_peft_model,PeftModel,prepare_model_for_kbit_training
from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration
from sklearn.model_selection import GroupKFold

root=Path(__file__).resolve().parent
data=root/'data'
sys.path.insert(0,str(data))
import submission,score
parser=argparse.ArgumentParser()
parser.add_argument('--fold',type=int,required=True,choices=[0,1,2,3,4])
parser.add_argument('--retrieval',default='hybrid')
parser.add_argument('--epochs',type=int,default=2)
parser.add_argument('--limit',type=int)
args=parser.parse_args()
seed=42+args.fold
np.random.seed(seed);random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
rng=np.random.default_rng(seed)
tr,te=[pd.read_csv(data/f'{p}.csv',dtype=str,keep_default_na=False) for p in ('train','test')]
qs=pd.concat([tr,te],ignore_index=True)
ret=pd.concat([pd.read_csv(root/(args.retrieval+s),dtype=str,keep_default_na=False) for s in ['-oof.csv','.csv']])
ret=ret.set_index('qid').loc[qs.qid].reset_index()
groups=tr.merge(pd.read_csv(data/'train_groups.csv'),on='qid')['group']
if args.fold<4:
    train,valid=list(GroupKFold(4).split(tr,groups=groups))[args.fold]
else:
    train=np.arange(len(tr));valid=np.arange(len(tr),len(qs))
if args.limit:
    valid=np.random.default_rng(42).permutation(valid)[:args.limit]
cor=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
weights=root/'qwen-nf4'
tok=AutoTokenizer.from_pretrained(weights,local_files_only=True,padding_side='left')
model=Qwen3_5ForConditionalGeneration.from_pretrained(weights,local_files_only=True,dtype=torch.float16,device_map={'':'cuda:0'},attn_implementation='sdpa')
system=('По вопросу и постам найди ответ на указанную дату. Выбирай факты о том же событии. '
        'Если подтверждено только намерение, допустим promised. Если информации нет, допустим no_info. '
        'Число указывай в запрошенных единицах, дату YYYY-MM-DD. Статус done, promised, postponed или cancelled. '
        'Для выбора укажи букву, для да/нет — yes или no. Верни только JSON {"answer":"...", "evidence":[номера постов]}.')
def prompt(i,ids):
    r=qs.iloc[i]
    terms={w[:4] for w in re.findall(r'\w{3,}',r.question.lower())}
    passages=[]
    for k,j in enumerate(ids):
        row=cor.loc[int(j)]
        assert str(row.date)<=r.asked_at
        text=row.text
        if len(text)>950:
            parts=re.split(r'(?<=[.!?])\s+|\n+',text)
            scores=[len(terms&{w[:4] for w in re.findall(r'\w{3,}',s.lower())}) for s in parts]
            ix=sorted(sorted(range(len(parts)),key=lambda z:-scores[z])[:4])
            text=' '.join(parts[z] for z in ix)[:1100]
        passages.append(f'[{k+1}] {row.date} {text}')
    content=f'Вопрос на {r.asked_at}: {r.question}\nФормат {r.answer_format}. {r.unit} {r.options}\n'+'\n'.join(passages)
    return tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':content}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
def train_pair(i):
    r=qs.iloc[i]
    ids=ret.evidence.iloc[i].split()
    gold=[j for j in r.evidence.split() if str(cor.loc[int(j),'date'])<=r.asked_at]
    if gold and (not set(gold)&set(ids) or rng.random()<.35):
        extras=list(rng.permutation(gold)[:2])
        ids=list(dict.fromkeys(extras+ids))[:5]
    rng.shuffle(ids)
    target={'answer':r.answer,'evidence':[k+1 for k,j in enumerate(ids) if j in gold]}
    prefix=tok.encode(prompt(i,ids),add_special_tokens=False)
    suffix=tok.encode(json.dumps(target,ensure_ascii=False,separators=(',',':'))+tok.eos_token,add_special_tokens=False)
    # Keep the question at the start and the assistant prefix at the end.
    if len(prefix)>1450:prefix=prefix[:1430]+prefix[-20:]
    return prefix+suffix,[-100]*len(prefix)+suffix
adapter=root/f'{args.retrieval}-adapter-{args.fold}'
if not (adapter/'adapter_model.safetensors').exists():
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    cfg=LoraConfig(r=8,lora_alpha=16,lora_dropout=.04,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM')
    model=get_peft_model(model,cfg)
    model.train();model.config.use_cache=False
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=8e-5,weight_decay=.01)
    opt.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        order=rng.permutation(train)
        for n,i in enumerate(order):
            ids,labels=train_pair(i)
            inp=torch.tensor([ids],device='cuda')
            with torch.autocast('cuda',dtype=torch.float16):
                loss=model(input_ids=inp,attention_mask=torch.ones_like(inp),labels=torch.tensor([labels],device='cuda')).loss
            if not torch.isfinite(loss):raise ArithmeticError('nonfinite loss')
            (loss/8).backward()
            if n%8==7 or n+1==len(order):
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1)
                opt.step();opt.zero_grad(set_to_none=True)
            if n%100==0:print('epoch',epoch,'step',n,'/',len(order),'loss',float(loss.detach()),flush=True)
    adapter.mkdir(exist_ok=True)
    model.save_pretrained(adapter)
else:model=PeftModel.from_pretrained(model,adapter)
model.eval();model.config.use_cache=True
model.gradient_checkpointing_disable()
outpath=root/f'{args.retrieval}-adapt-{args.fold}.csv'
done=set(pd.read_csv(outpath).qid) if outpath.exists() else set()
import csv
for i in valid:
    r=qs.iloc[i]
    if r.qid in done:continue
    ids=ret.evidence.iloc[i].split()
    inp=tok(prompt(i,ids),return_tensors='pt').to('cuda')
    with torch.inference_mode():
        tokens=model.generate(**inp,max_new_tokens=55,do_sample=False,pad_token_id=tok.pad_token_id)
    text=tok.decode(tokens[0,inp.input_ids.shape[1]:],skip_special_tokens=True)
    try:
        obj=json.loads(text[text.index('{'):text.rindex('}')+1])
        a=str(obj['answer']).strip().lower()
        evid=obj.get('evidence',[])
    except (ValueError,TypeError,KeyError):a,evid=ret.answer.iloc[i],[]
    if not submission.valid_answer(a,r.answer_format):a=ret.answer.iloc[i]
    chosen=[ids[int(k)-1] for k in evid if str(k).isdigit() and 1<=int(k)<=len(ids)] if isinstance(evid,list) else []
    header=not outpath.exists()
    with outpath.open('a',newline='') as f:
        w=csv.writer(f)
        if header:w.writerow(['qid','answer','evidence'])
        w.writerow([r.qid,a,' '.join(dict.fromkeys(chosen+ids))])
if args.fold<4:
    pred=pd.read_csv(outpath,dtype=str,keep_default_na=False)
    preds={r.qid:dict(answer=r.answer,evidence=r.evidence.split()) for r in pred.itertuples()}
    rows=[score.score_item(g,preds[g['id']]) for g in score.load_gold([str(data/'train.csv')]) if g['id'] in preds]
    print('Held-out',len(rows),score.total(rows),flush=True)
