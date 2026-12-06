"""Answer with a local Qwen reader. Read only retrieved posts dated at or before D."""
import argparse,json,re,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'data'))
import submission,score
parser=argparse.ArgumentParser()
parser.add_argument('--split',choices=['train','test'],required=True)
parser.add_argument('--retrieval',default='hybrid')
parser.add_argument('--batch',type=int,default=3)
parser.add_argument('--limit',type=int)
parser.add_argument('--compact',action='store_true',help='Start from an answer-first JSON prefix and generate only answer and evidence.')
args=parser.parse_args()
torch.manual_seed(42)
qs=pd.read_csv(root/'data'/f'{args.split}.csv',dtype=str,keep_default_na=False)
ret=pd.read_csv(root/(args.retrieval+('-oof.csv' if args.split=='train' else '.csv')),dtype=str,keep_default_na=False)
qs=qs.merge(ret.rename(columns={'evidence':'retrieved','answer':'fallback'}),on='qid',validate='1:1')
if args.limit:
    # One fixed group fold for pilot comparisons; all group members stay together.
    from sklearn.model_selection import GroupKFold
    gr=qs.merge(pd.read_csv(root/'data/train_groups.csv'),on='qid')['group']
    _,va=next(GroupKFold(4).split(qs,groups=gr))
    qs=qs.iloc[va].sample(frac=1,random_state=42).head(args.limit)
cor=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')
variant='direct' if args.compact else 'qwen'
outpath=root/f'{args.retrieval}-{variant}-{args.split}.jsonl'
done={json.loads(s)['qid'] for s in outpath.read_text().splitlines()} if outpath.exists() else set()
weights=root/'qwen-nf4'
tok=AutoTokenizer.from_pretrained(weights,local_files_only=True,padding_side='left')
model=Qwen3_5ForConditionalGeneration.from_pretrained(weights,local_files_only=True,dtype=torch.float16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
formats={'number':'число без единиц, дробная часть через точку','status':'done, promised, postponed или cancelled','choice':'буква a, b, c или d','yesno':'yes или no','date':'дата YYYY-MM-DD'}
system=('Ты отвечаешь по архиву городских новостей. Учитывай состояние на дату вопроса. '
        'Если событие только обещано и подтверждения выполнения нет, допустим promised. Если сведений нет, допустим no_info. '
        'Для даты публикация и дата описанного события могут различаться. Для числа учти запрошенную единицу, вычисли разность или отношение, если этого требует вопрос. '
        'Ответь JSON с полями reason (одно короткое обоснование), answer и evidence (номера подходящих выдержек от 1 до 5 в порядке полезности).')
if args.compact:
    system=system[:system.index('Ответь JSON')]+('Верни только объект {"answer":"значение","evidence":[1,2]}. '
           'Список содержит номера постов, которые подтверждают ответ. Если вопрос подразумевает выбор, верни только букву.')
prefix='{"answer":"' if args.compact else ''
def make(r):
    ids=[int(i) for i in r.retrieved.split()]
    passages=[]
    for k,j in enumerate(ids,1):
        row=cor.loc[j];assert str(row.date)<=r.asked_at
        text=row.text
        if len(text)>1600:
            parts=re.split(r'(?<=[.!?])\s+|\n+',text)
            words=lambda s:{w[:5] for w in re.findall(r'\w{3,}',s.lower())}
            q=words(r.question)
            chosen=sorted(sorted(range(len(parts)),key=lambda i:len(words(parts[i])&q),reverse=True)[:7])
            text=' '.join(parts[i] for i in chosen)[:1700]
        passages.append(f'[{k}] {row.date} {text}')
    prompt='\n'.join(passages)+f'\nДата вопроса: {r.asked_at}\nВопрос: {r.question}\nФормат: {formats[r.answer_format]}\nЕдиница: {r.unit}\nВарианты: {r.options}'
    return tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':prompt}],add_generation_prompt=True,enable_thinking=False,tokenize=False)+prefix
def parse(raw,r):
    raw=raw.split('</think>')[-1]
    try:
        obj=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
        a=str(obj['answer']).lower().strip().replace(',','.') if r.answer_format=='number' else str(obj['answer']).lower().strip()
        ev=obj.get('evidence',[])
    except (ValueError,KeyError,TypeError):
        m=re.search(r'["\x27]answer["\x27]\s*:\s*["\x27]?([^"\x27,}\n]+)',raw)
        a=m[1].strip().lower() if m else ''
        ev=[]
    if r.answer_format=='choice' and re.fullmatch(r'[abcd][).]?',a):a=a[0]
    if r.answer_format=='yesno':a={'да':'yes','нет':'no'}.get(a,a)
    if not submission.valid_answer(a,r.answer_format):a=r.fallback
    ids=r.retrieved.split()
    chosen=[]
    if isinstance(ev,list):
        for i in ev:
            if str(i).isdigit() and 1<=int(i)<=len(ids):chosen.append(ids[int(i)-1])
    return a,' '.join(dict.fromkeys(chosen+ids))
pending=[r for r in qs.itertuples() if r.qid not in done]
pending.sort(key=lambda r:sum(len(cor.loc[int(j),'text']) for j in r.retrieved.split()))
for start in range(0,len(pending),args.batch):
    batch=pending[start:start+args.batch]
    inputs=tok([make(r) for r in batch],padding=True,truncation=True,max_length=3840,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        generated=model.generate(**inputs,max_new_tokens=38 if args.compact else 120,do_sample=False,pad_token_id=tok.pad_token_id)
    texts=tok.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)
    with outpath.open('a') as f:
        for r,raw in zip(batch,texts):
            raw=prefix+raw
            ans,ev=parse(raw,r)
            f.write(json.dumps(dict(qid=r.qid,answer=ans,evidence=ev,raw=raw),ensure_ascii=False)+'\n')
    if start%(args.batch*8)==0:print(start,len(pending),flush=True)
df=pd.read_json(outpath,lines=True,dtype=False).set_index('qid').loc[qs.qid].reset_index()[['qid','answer','evidence']]
df.to_csv(outpath.with_suffix('.csv'),index=False)
if args.split=='train':
    gold=score.load_gold([str(root/'data/train.csv')])
    preds={r.qid:dict(answer=str(r.answer),evidence=r.evidence.split()) for r in df.itertuples()}
    result=score.summarize([score.score_item(g,preds[g['id']]) for g in gold if g['id'] in preds])
    print('Grouped OOF',result['S'],result['level'],flush=True)
