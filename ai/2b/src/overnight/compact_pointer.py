"""Predict the two publication indices of a calendar calculation."""
import math
import re

import numpy as np


instruction=(
    'Подбери два сообщения для расчёта срока. '
    'Первое подтверждает начало, второе подтверждает конец. '
    'Выведи только два номера через пробел, например 2 5.'
)


def events(text):
    stripped = re.split(r'(?:ответ\s*[-–—:]|ответьте|округлите)', text, flags=re.I)[0].strip()
    parts = re.split(r'\b(?:между|с момента|со дня|от момента|с начала|от|после)\b', stripped, maxsplit=1, flags=re.I)
    body = parts[-1]
    chunks = re.split(r'\s+до\s+|,?\s+и\s+(?=(?:новост|извест|сообщ|объяв|момент|дн[еёя]|тем,?\s+что))', body, maxsplit=1, flags=re.I)
    if len(chunks) == 1:
        chunks = re.split(r',?\s+и\s+', body, maxsplit=1, flags=re.I)
    if len(chunks) == 1:
        return [stripped, stripped]
    return [s.strip(' .?!,—') or stripped for s in chunks]


def operator(unit):
    for op,clue in [('days',r'день|дн|сут'),('months',r'месяц'),('years',r'лет|год')]:
        if re.search(clue,unit.lower()):
            return op


def pointer_tokens(tok,vocab):
    def single(text):
        codes=vocab.encode(tok.encode(text,add_special_tokens=False))
        if len(codes)!=1:
            raise ValueError(f'Expected one token for {text!r}')
        return codes[0]
    return [single(str(n)) for n in range(1,10)],single(' ')


def pairs(model,seq,dates,codes,separator,compute,op):
    import torch

    if not op or len(set(dates))<2:
        return []
    length=len(dates)
    codes=codes[:length]

    def scores(prefix,positions):
        x=torch.tensor([prefix],device='cuda')
        logits=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,
                     logits_to_keep=1).logits[0,-1].float()
        return logits[[codes[i] for i in positions]].log_softmax(0).cpu().numpy()

    first=[i for i,a in enumerate(dates) if any(a<b for b in dates)]
    probabilities=scores(seq,first)
    order=np.argsort(-probabilities,kind='stable')[:3]
    proposals=[]
    for pos in order:
        i=first[int(pos)]
        later=[j for j,b in enumerate(dates) if dates[i]<b]
        endings=scores([*seq,codes[i],separator],later)
        for j,p in zip(later,endings):
            value,valid=compute(f'{op}(@{i+1},@{j+1})',dates)
            if valid:
                proposals.append((value,i,j,math.exp(float(probabilities[pos]+p))))
    return proposals


def choose(options,prior,normalize,equal):
    if not options:
        return None
    numeric=np.array([float(a) for a,_,_,_ in options])
    weights=np.array([v for *_,v in options])
    matching=np.abs(numeric[:,None]-numeric[None,:])<=.01*np.abs(numeric[None,:])
    masses=matching@weights
    strongest=int(masses.argmax())
    old,_=normalize(prior,'number')
    old_mass=sum(v for (a,_,_,v) in options if equal(float(a),old,'number'))
    if masses[strongest]<.44 or masses[strongest]-old_mass<.18:
        return None
    a,i,j,_=options[strongest]
    return a,i,j,float(masses[strongest])
