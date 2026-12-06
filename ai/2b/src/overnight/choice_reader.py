"""Score admissible answer choices by one decoder forward pass over the official archive context."""
from pathlib import Path
import argparse,json,re,sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'data'));import submission
parser=argparse.ArgumentParser()
parser.add_argument('--retrieval',default='hybrid')
parser.add_argument('--batch',type=int,default=3)
args=parser.parse_args()
tr,te=[pd.read_csv(root/'data'/f'{s}.csv',dtype=str,keep_default_na=False) for s in ('train','test')]
qs=pd.concat([tr,te],ignore_index=True)
retr=pd.concat([pd.read_csv(root/(args.retrieval+x),dtype=str,keep_default_na=False) for x in ('-oof.csv','.csv')]).set_index('qid').loc[qs.qid]
pools=json.loads((root/'arithmetic-candidates.json').read_text())
cor=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')
tok=AutoTokenizer.from_pretrained(root/'qwen-nf4',local_files_only=True,padding_side='left')
model=Qwen3_5ForConditionalGeneration.from_pretrained(root/'qwen-nf4',local_files_only=True,dtype=torch.float16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
letters='ABCDEFGHIJKLMNO'
symbol_ids=[tok.encode(x,add_special_tokens=False) for x in letters]
assert all(len(x)==1 for x in symbol_ids) and len({x[0] for x in symbol_ids})==len(symbol_ids)
symbol_ids=[x[0] for x in symbol_ids]
def candidates(i):
    q=qs.iloc[i];fixed={'yesno':['yes','no'],'status':['done','promised','postponed','cancelled'],'choice':list('abcd')}
    values=fixed[q.answer_format].copy() if q.answer_format in fixed else list(pools[q.qid][:10])
    values+=['no_info','promised',retr.answer.iloc[i]]
    return [a for a in dict.fromkeys(values) if submission.valid_answer(a,q.answer_format)]
def snippet(text,question):
    if len(text)<950:return text
    terms={w[:5] for w in re.findall(r'\w{3,}',question.lower())}
    sentences=re.split(r'(?<=[.!?])\s+|\n+',text)
    quality=[len(terms&{w[:5] for w in re.findall(r'\w{3,}',s.lower())}) for s in sentences]
    ix=sorted(sorted(range(len(sentences)),key=lambda k:-quality[k])[:5])
    return ' '.join(sentences[k] for k in ix)[:1150]
system=('Ответь по городскому архиву на дату вопроса. Сопоставь объект и факты, учти последовательность событий. '
        'Если есть только намерение, выбери promised, если информации нет — no_info. '
        'Посчитай разность или интервал, если это требуется. Из списка кандидатов выбери один. Верни только латинскую букву кандидата.')
def prompt(i,order,values):
    q=qs.iloc[i];posts=[]
    for j in map(int,retr.evidence.iloc[i].split()):
        doc=cor.loc[j];assert str(doc.date)<=q.asked_at
        posts.append(str(doc.date)+' '+snippet(doc.text,q.question))
    options=q.options if q.answer_format=='choice' else ''
    choices='\n'.join(f'{letters[k]}) {values[idx]}' for k,idx in enumerate(order))
    user='\n'.join(posts)+f'\nВопрос на {q.asked_at}: {q.question}\nЕдиницы: {q.unit}. Варианты вопроса: {options}\nКандидаты ответа:\n'+choices
    return tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':user}],add_generation_prompt=True,tokenize=False,enable_thinking=False)+'Буква:'
out=root/f'{args.retrieval}-choices.jsonl'
done={json.loads(line)['qid'] for line in out.read_text().splitlines()} if out.exists() else set()
remaining=[i for i,qid in enumerate(qs.qid) if qid not in done]
remaining.sort(key=lambda i:sum(len(cor.loc[int(j),'text']) for j in retr.evidence.iloc[i].split()))
for start in range(0,len(remaining),args.batch):
    indices=remaining[start:start+args.batch]
    values=[candidates(i) for i in indices]
    result=[np.zeros((2,len(v))) for v in values]
    for k in range(2):
        # Reverse a seeded permutation on the second pass to reduce letter-position effects.
        orders=[np.random.default_rng(42+i).permutation(len(v))[::1 if k==0 else -1] for i,v in zip(indices,values)]
        inp=tok([prompt(i,order,v) for i,order,v in zip(indices,orders,values)],return_tensors='pt',padding=True,truncation=True,max_length=3600).to('cuda')
        with torch.inference_mode():
            logits=model(**inp,logits_to_keep=1,use_cache=False).logits[:,-1,symbol_ids].float().cpu().numpy()
        for j,order in enumerate(orders):
            s=logits[j,:len(order)];result[j][k,order]=s-s.mean()
    with out.open('a') as f:
        for i,v,s in zip(indices,values,result):
            f.write(json.dumps({'qid':qs.qid.iloc[i],'values':v,'scores':s.tolist()},ensure_ascii=False)+'\n')
    if start%(args.batch*20)==0:print('choice scored',start,len(remaining),flush=True)
