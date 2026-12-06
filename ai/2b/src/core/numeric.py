import re
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
months=['январ','феврал','март','апрел','ма','июн','июл','август','сентябр','октябр','ноябр','декабр']
def candidates(r,ix,texts,dates,words):
    fmt=r.answer_format
    q=set(words(r.question))
    unit=set(words(r.unit))
    pool=[]
    def add(ans,rank,src,start,end,kind):
        prefix=src[max(0,start-90):start]
        suffix=src[end:end+90]
        try: mag=np.log1p(abs(float(ans)))
        except ValueError: mag=0
        pool.append((ans,[rank,start/max(len(src),1),kind,mag,len(q&set(words(prefix+' '+suffix))),len(unit&set(words(suffix[:24]))),float(ans in r.question),float('до ' in prefix[-7:]),float('с ' in prefix[-4:]),float('план' in prefix),float('руб' in suffix[:22]),float('%' in suffix[:8]),float('дн' in suffix[:15]),float('млн' in suffix[:12])]))
    for rank,j in enumerate(ix[:5]):
        src=texts[j].lower().replace('\xa0',' ')
        pub=pd.Timestamp(dates[j])
        if fmt=='date':
            add(dates[j],rank,src,0,0,0)
            for shift,word in [(1,'завтра'),(0,'сегодня'),(-1,'вчера')]:
                if word in src:add(str((pub+pd.Timedelta(days=shift)).date()),rank,src,src.find(word),src.find(word)+len(word),1)
            for m in re.finditer(r'\b(\d{1,2})\s+([а-я]+)(?:\s+(20\d\d))?',src):
                k=next((i for i,w in enumerate(months,1) if m[2].startswith(w)),None)
                if k is None:continue
                try:d=pd.Timestamp(year=int(m[3] or pub.year),month=k,day=int(m[1]))
                except ValueError:continue
                add(str(d.date()),rank,src,m.start(),m.end(),2)
        else:
            for m in re.finditer(r'(?<!\d)\d+(?: \d{3})*(?:[.,]\d+)?',src):
                val=float(m[0].replace(' ','').replace(',','.'))
                add(f'{val:g}' if val<1e6 else str(int(val)),rank,src,m.start(),m.end(),3)
                tail=src[m.end():m.end()+16]
                for key,scale in [('миллион',1e6),('млн',1e6),('тысяч',1000),('тыс',1000),('миллиард',1e9),('млрд',1e9)]:
                    if tail.strip().startswith(key) and r.unit=='руб':add(str(int(val*scale)),rank,src,m.start(),m.end(),4)
    for a in ['promised','no_info']:
        add(a,5,'',0,0,5 if a=='promised' else 6)
    cnt=Counter(a for a,v in pool)
    return [(a,v+[cnt[a],len(pool),float(fmt=='date')]) for a,v in pool]
def choose(trainrows,validrows):
    X=[];y=[];weights=[]
    for r,pool in trainrows:
        for a,f in pool:
            ok=a==r.answer
            if r.answer_format=='number':
                try:ok=abs(float(a)-float(r.answer))<=.01*abs(float(r.answer))
                except ValueError:pass
            X.append(f);y.append(ok);weights.append(1/len(pool)**.5)
    model=HistGradientBoostingClassifier(max_iter=95,max_leaf_nodes=12,min_samples_leaf=25,l2_regularization=4,random_state=42).fit(X,y,sample_weight=weights)
    return [pool[np.argmax(model.predict_proba([v for a,v in pool])[:,1])][0] for pool in validrows]
