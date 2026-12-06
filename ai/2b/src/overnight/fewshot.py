"""Answer from dated posts, with examples from other training stories."""
from pathlib import Path
import json
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

here = Path(__file__).resolve().parent
data = here/'data'
sys.path.insert(0,str(data))
import submission

def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False)

train,test = [read(data/f'{part}.csv') for part in ('train','test')]
questions = pd.concat([train,test],ignore_index=True)
groups = read(data/'train_groups.csv').set_index('qid').loc[train.qid,'group']
folds = list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
corpus = pd.read_parquet(data/'corpus.parquet').set_index('post_id')
retrieved = pd.concat([read(here.parent/('arithmetic-dense'+suffix+'.csv'))
                       for suffix in ('-oof','')]).set_index('qid')
similarity = np.load(here.parent/'e5-vectors.npy',mmap_mode='r')[:len(questions)]
formats = {'number':'число без единиц', 'date':'дату YYYY-MM-DD', 'choice':'букву a, b, c или d',
           'status':'done, promised, postponed или cancelled', 'yesno':'yes или no'}
system = ('Ты читаешь архив городских новостей. Найди факты про объект вопроса. '
          'Соблюдай хронологию. Для чисел считай в указанных единицах. '
          'Отличай факт обещания от факта исполнения. Если спрашивают о выполнении, '
          'а подтверждено только намерение, допустим promised. При полном отсутствии '
          'сведений допустим no_info. Отвечай только одним значением.')
tokenizer = AutoTokenizer.from_pretrained(here/'qwen-nf4',local_files_only=True)
torch.manual_seed(42)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    here/'qwen-nf4',local_files_only=True,device_map={'':'cuda:0'},
    dtype=torch.float16,attn_implementation='sdpa').eval()

def snippet(text,question):
    if len(text)<950:
        return text
    def terms(s):
        return {w[:5] for w in re.findall(r'\w{3,}',s.lower())}
    q = terms(question)
    sentences = re.split(r'(?<=[.!?])\s+|\n+',text)
    relevance = [len(q&terms(s)) for s in sentences]
    order = sorted(range(len(sentences)),key=lambda k:-relevance[k])[:4]
    return ' '.join(sentences[k] for k in sorted(order))[:1050]

def extract(raw,fmt,fallback):
    text = raw.strip().lower().replace('ответ:', '').strip(' \n\t"*`')
    special = re.match(r'^(no_info|promised|postponed|cancelled|done|yes|no|skip)\b',text)
    if special:
        value = special[1]
    elif fmt=='number':
        m = re.match(r'^[-+]?\d+(?:[ \xa0]\d{3})*(?:[.,]\d+)?',text)
        value = re.sub(r'[ \xa0]','',m[0]).replace(',','.') if m else ''
    elif fmt=='date':
        value = text[:10]
    else:
        value = {'да':'yes','нет':'no'}.get(text.rstrip('.'),text.rstrip('.)'))
        if fmt=='choice' and re.match(r'^[abcd]\b',value):
            value = value[0]
    return value if submission.valid_answer(value,fmt) else fallback

out = here/'fewshot.jsonl'
done = {json.loads(s)['qid'] for s in out.read_text().splitlines()} if out.exists() else set()
for fold,(fit,held) in enumerate(folds):
    for i in held:
        r = questions.iloc[i]
        if r.qid in done:
            continue
        choices = fit[train.answer_format.iloc[fit].values==r.answer_format]
        sim = similarity[choices] @ similarity[i]
        if r.unit:
            sim += .14*(train.unit.iloc[choices].values==r.unit)
        examples = []
        seen = set()
        for k in choices[np.argsort(-sim,kind='stable')]:
            if groups.iloc[k] in seen: continue
            seen.add(groups.iloc[k])
            t = train.iloc[k]
            examples.append(f'{t.question} {t.options} ({t.unit})\nОтвет: {t.answer}')
            if len(examples)==3: break
        pred = retrieved.loc[r.qid]
        posts = []
        for pid in pred.evidence.split():
            doc = corpus.loc[int(pid)]
            assert str(doc.date)<=r.asked_at
            posts.append(f'{doc.date}. {snippet(doc.text,r.question)}')
        message = ('Примеры формата ответа:\n'+'\n'.join(examples)+'\n\nАрхив для нового вопроса:\n'
                   +'\n\n'.join(posts)+f'\nДата вопроса: {r.asked_at}\n{r.question}\n{r.options}\n'
                   +f'Укажи {formats[r.answer_format]}. Единица: {r.unit}')
        prompt = tokenizer.apply_chat_template([{'role':'system','content':system},
                {'role':'user','content':message}],add_generation_prompt=True,
                tokenize=False,enable_thinking=False)
        inputs = tokenizer(prompt,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            output = model.generate(**inputs,max_new_tokens=18,do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
        raw = tokenizer.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True)
        record = dict(qid=r.qid,answer=extract(raw,r.answer_format,pred.answer),
                      evidence=pred.evidence,raw=raw,fold=fold)
        with out.open('a') as f:
            f.write(json.dumps(record,ensure_ascii=False)+'\n')
        done.add(r.qid)
        if len(done)%50==0:
            print(len(done),'/',len(questions),flush=True)

frame = pd.read_json(out,lines=True,dtype=False).set_index('qid')
assert frame.index.is_unique
for q,suffix in [(train,'-oof'),(test,'')]:
    frame.loc[q.qid,['answer','evidence']].to_csv(here/f'fewshot{suffix}.csv')
