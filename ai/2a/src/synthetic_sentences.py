"""Construct evidence-grounded training pairs from sentences and substitutions in training posts."""
from collections import defaultdict
from difflib import SequenceMatcher
import re
import numpy as np
import pandas as pd
from transfer_edits import replacements,spans

def build(frame,seed=42,limit=9500):
    rng=np.random.default_rng(seed)
    table=replacements(frame)
    posts=frame.text.unique()
    shape=lambda s:(s[-2:].lower(),min(3,len(s)//5))
    names=defaultdict(set)
    number_pool=defaultdict(set)
    for doc in posts:
        for match in re.finditer(r'(?<![.!?]\s)\b[А-ЯЁ][а-яё]{3,}\b',doc):
            names[shape(match.group())].add(match.group())
        for match in re.finditer(r'\b\d{1,5}\b',doc):
            term=match.group()
            if len(term)<5:number_pool[len(term)].add(term)
    names={k:sorted(v) for k,v in names.items()}
    rows=[]
    for doc in posts:
        sentences=[s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',doc)]
        for original in sentences:
            lex=spans(original)
            if not 6<=len(lex)<=60 or len(original)<35:continue
            text=original.lower()
            options=[]
            for i,(w,l,h) in enumerate(lex):
                if w.isdecimal() and len(w)<5:
                    a=int(w)
                    if 1900<=a<=2100:deltas=[-2,-1,1,2]
                    elif 1<=a<=31:deltas=[-2,-1,1,2,7]
                    else:deltas=[-2,-1,1,2,5,10]
                    alternatives=[str(a+d) for d in deltas if a+d>0]
                    options.extend((l,h,b,'quantity') for b in alternatives)
                for size in range(1,min(4,len(lex)-i)+1):
                    end=lex[i+size-1][2];phrase=text[l:end]
                    for alt,count in table.get(phrase,{}).items():options.append((l,end,alt,'observed'))
                surface=original[l:h]
                if i>0 and surface.istitle() and len(surface)>3:
                    pool=names.get(shape(surface),[])
                    if pool:
                        for hidx in rng.choice(len(pool),min(3,len(pool)),replace=False):options.append((l,h,pool[hidx],'name'))
            rng.shuffle(options)
            accepted=0
            for l,h,b,kind in sorted(options,key=lambda x:x[-1]!='observed'):
                a=original[l:h]
                if a.lower()==b.lower() or len(b)<1:continue
                before=re.compile(r'(?<!\w)'+re.escape(a)+r'(?!\w)',re.I)
                if len(before.findall(doc))!=1 or re.search(r'(?<!\w)'+re.escape(b)+r'(?!\w)',doc,re.I):continue
                replacement=b.capitalize() if a.istitle() else b
                other=original[:l]+replacement+original[h:]
                # Cropping introductory or trailing punctuation provides distinct but truth-preserving renderings.
                stripped=lambda s:re.sub(r'^[^\w⟦]+','',s).strip().rstrip('.!?:;')
                true,false=stripped(original),stripped(other)
                if not true or true==false:continue
                rows.extend([(doc,true,'supported'),(doc,false,'contradicted')])
                if kind!='name' and rng.random()<.35:
                    changed=before.sub(lambda _:replacement,doc)
                    rows.extend([(changed,true,'contradicted'),(changed,false,'supported')])
                accepted+=1
                if accepted>=1:break
    generated=pd.DataFrame(rows,columns=['text','claim','label']).drop_duplicates(['text','claim'])
    if len(generated)>limit:generated=generated.sample(n=limit,random_state=seed)
    return generated.reset_index(drop=True)
