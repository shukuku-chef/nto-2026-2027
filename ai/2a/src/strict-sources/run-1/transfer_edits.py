"""Generate additional minimal pairs using replacements observed within training posts."""
import re
from collections import Counter,defaultdict
from difflib import SequenceMatcher
import pandas as pd

pattern=re.compile(r'⟦[^⟧]+⟧|\d+(?:[.,:]\d+)?|[а-яёa-z]+|[^\w\s]',re.I)
def spans(s):
    return [(m.group().lower(),m.start(),m.end()) for m in pattern.finditer(s)]
def replacements(frame):
    table=defaultdict(Counter)
    for _,g in frame.groupby('text',sort=False):
        negatives=[(s,spans(s)) for s in g.loc[g.label=='contradicted','claim']]
        for sentence in g.loc[g.label=='supported','claim']:
            a=spans(sentence);aw=[v[0] for v in a]
            for negative,b in negatives:
                matcher=SequenceMatcher(None,aw,[v[0] for v in b],autojunk=False)
                if matcher.ratio()<.70:continue
                changes=[v for v in matcher.get_opcodes() if v[0]!='equal']
                if len(changes)!=1:continue
                _,p,q,k,m=changes[0]
                if not(0<q-p<=4 and 0<m-k<=4):continue
                src=sentence[a[p][1]:a[q-1][2]].lower();dst=negative[b[k][1]:b[m-1][2]].lower()
                if len(src)<2 or len(dst)<2 or any('⟦' in w for w in (src,dst)):continue
                if not re.search(r'\w',src) or not re.search(r'\w',dst):continue
                table[src][dst]+=1
    return table

def synthetic_pairs(frame):
    lookup=replacements(frame)
    rows=[]
    for idx,r in frame.loc[frame.label=='supported'].iterrows():
        claim=r.claim;post=r.text;text=claim.lower();src=post.lower()
        parts=spans(claim);options=[]
        for i,(word,start,stop) in enumerate(parts):
            for n in range(1,min(4,len(parts)-i)+1):
                end=parts[i+n-1][2];part=text[start:end]
                if part not in lookup or part not in src:continue
                for neg,count in lookup[part].most_common(4):
                    if neg in src or neg in text:continue
                    options.append((1+count/10+len(part)/100,start,end,part,neg))
            if re.fullmatch(r'\d{1,5}',word) and word in src:
                val=int(word)
                if val==0:continue
                for delta in (-1,1,2):
                    alt=str(val+delta)
                    if val+delta<=0 or re.search(r'(?<!\d)'+alt+r'(?!\d)',src):continue
                    options.append((1.0,start,stop,word,alt))
        seen=set()
        for _,i,j,old,new in sorted(options,reverse=True):
            if len(seen)>=3:break
            if old in seen:continue
            # Require the source fact to be uniquely anchored by exact token boundaries.
            rx=re.compile(r'(?<!\w)'+re.escape(old)+r'(?!\w)',re.I)
            if len(list(rx.finditer(post)))!=1:continue
            seen.add(old)
            replacement=new.capitalize() if claim[i:j].istitle() else new
            changed=claim[:i]+replacement+claim[j:]
            counter=rx.sub(lambda m:new.capitalize() if m.group().istitle() else new,post)
            rows.extend([(idx,post,changed,'contradicted'),(idx,counter,claim,'contradicted'),(idx,counter,changed,'supported')])
    return pd.DataFrame(rows,columns=['source','text','claim','label']).drop_duplicates(['text','claim'])
