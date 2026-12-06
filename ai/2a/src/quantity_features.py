"""Align dates, times, quantities and their semantic roles in a claim with those in its post."""
from collections import namedtuple
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
import re
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
Atom=namedtuple('Atom','value kind unit role context start end')
token=re.compile(r'⟦[^⟧]+⟧|\d+(?:[.,]\d+)?|[а-яёa-z]+|[^\w\s]',re.I)
def lem(w):
    return w[:5] if len(w)>5 else w
values={}
def add(v,s):
    for word in s.split():values[word]=v
for v,forms in enumerate(['ноль нуля нулю','один одна одно одного одной одним первую первый первого первая','два две двух двумя второй второго вторую','три трех трем тремя третий третьего третью','четыре четырех четырем четырьмя четвертый четвертого четвертую','пять пяти пятый пятого пятую','шесть шести шестой шестого шестую','семь семи седьмой седьмого седьмую','восемь восьми восьмой восьмого восьмую','девять девяти девятый девятого','десять десяти десятый десятого','одиннадцать одиннадцати','двенадцать двенадцати','тринадцать тринадцати','четырнадцать четырнадцати','пятнадцать пятнадцати','шестнадцать шестнадцати','семнадцать семнадцати','восемнадцать восемнадцати','девятнадцать девятнадцати']):add(v,forms)
for v,s in [(20,'двадцать двадцати'),(30,'тридцать тридцати'),(40,'сорок сорока'),(50,'пятьдесят пятидесяти'),(60,'шестьдесят шестидесяти'),(70,'семьдесят семидесяти'),(80,'восемьдесят восьмидесяти'),(90,'девяносто девяноста'),(100,'сто ста'),(200,'двести двухсот'),(300,'триста трехсот'),(400,'четыреста четырехсот'),(500,'пятьсот пятисот'),(1000,'тысяча тысячу тысячи тысяч'),(1.5,'полтора полторы'),(.5,'половина половину'),(2,'пара пару')]:add(v,s)
months=['январ','феврал','март','апрел','мая','июн','июл','август','сентябр','октябр','ноябр','декабр']
units={'мину':'minutes','час':'hours','сут':'days','дн':'days','ден':'days','недел':'weeks','месяц':'months','год':'years','лет':'years','руб':'rub','килом':'km','метр':'m','процен':'percent','%':'percent','челов':'people','участ':'people','маршр':'route','номер':'number','миллион':'million','млн':'million','тыс':'thousand','литр':'litres','гекта':'ha','этаж':'floor'}
roles={'до':'end','по':'end','законч':'end','заверш':'end','с':'start','от':'start','начн':'start','старт':'start','после':'after','позже':'after','раньше':'before','перед':'before','около':'approx','почти':'approx','более':'above','свыше':'above','менее':'below','между':'range','перен':'move','№':'number','номер':'number','на':'on','в':'at','к':'by'}
def prefix(w,lookup):
    for k,v in lookup.items():
        if w==k or (len(k)>=3 and w.startswith(k)):return v
    return ''
@lru_cache(maxsize=12000)
def parse(text):
    terms=[(m.group().lower().replace('ё','е'),m.start(),m.end()) for m in token.finditer(text)]
    ws=[w for w,_,_ in terms];atoms=[]
    def emit(value,kind,i,j,unit=''):
        before=ws[max(0,i-4):i];after=ws[j:j+4]
        role=next((s for w in before[::-1] if (s:=prefix(w,roles))), '')
        if not unit:unit=next((s for w in after[:2] if (s:=prefix(w,units))), '')
        ctx={lem(w) for w in ws[max(0,i-7):i]+ws[j:j+7] if len(w)>2 and w.isalpha()}
        atoms.append(Atom(float(value),kind,unit,role,ctx,terms[i][1],terms[j-1][2]))
    for i,w in enumerate(ws):
        if w.startswith('⟦'):
            continue
        try:v=float(w.replace(',','.'))
        except ValueError:v=values.get(w)
        if v is None:continue
        j=i+1
        emit(v,'number',i,j)
        if w in values and v>=20 and j<len(ws) and ws[j] in values and 0<values[ws[j]]<10:
            v+=values[ws[j]];j+=1;emit(v,'number',i,j)
        if j<len(ws):
            nextw=ws[j]
            month=next((k+1 for k,m in enumerate(months) if nextw.startswith(m)),None)
            if 1<=v<=31 and month:emit(month*32+v,'date',i,j+1,'date')
            if nextw==':' and j+1<len(ws) and ws[j+1].isdigit() and v<=24 and int(ws[j+1])<60:emit(v*60+int(ws[j+1]),'time',i,j+2,'minutes')
            if nextw in ['тыс','тысяч','тысячи','тысяча']:emit(v*1000,'number',i,j+1)
            if nextw.startswith('миллион') or nextw=='млн':emit(v*1000000,'number',i,j+1)
            if nextw.isdigit() and len(nextw)==3 and w.isdigit() and len(w)<=3 and terms[j][1]-terms[i][2]==1:emit(v*1000+int(nextw),'number',i,j+1)
            unit=prefix(nextw,units)
            if unit in ['hours','minutes']:emit(v*(60 if unit=='hours' else 1),'duration',i,j+1,'minutes')
            if unit in ['km','m']:emit(v*(1000 if unit=='km' else 1),'distance',i,j+1,'m')
        if re.fullmatch(r'\d{1,2}\.\d{1,2}',w):
            a,b=map(int,w.split('.'))
            if 1<=a<=31 and 1<=b<=12:emit(32*b+a,'date',i,j,'date')
        if 1900<=v<=2100:emit(v,'year',i,j,'year')
    return terms,atoms
def score(query,ref):
    if not query:return np.zeros(34)
    per=[]
    for a in query:
        cand=[b for b in ref if b.kind==a.kind]
        vals=[]
        for b in cand:
            context=len(a.context&b.context)/max(1,np.sqrt(len(a.context)*len(b.context)))
            role=bool(a.role) and a.role==b.role
            unit=bool(a.unit) and a.unit==b.unit
            compatible=context+.45*unit+.35*role
            vals.append((abs(a.value-b.value)<1e-7,compatible,role,unit,context,abs(a.value-b.value)))
        same=[v for v in vals if v[0]];diff=[v for v in vals if not v[0]]
        own=max((v[1] for v in same),default=0);other=max((v[1] for v in diff),default=0)
        per.append([bool(same),len(same),own,other,own-other,max((v[4] for v in same),default=0),
                    any(v[2] for v in same),any(v[3] for v in same),any(v[2] and v[3] for v in same),
                    bool(same) and own>=other,any(v[5]==1 for v in diff),min((v[5]/max(1,abs(a.value)) for v in vals),default=1),
                    len(cand),a.kind!='number',bool(a.role),bool(a.unit)])
    arr=np.array(per)
    return np.r_[len(query),len(ref),arr.mean(0),arr.min(0)]
def main():
    tr,te=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
    df=pd.concat([tr,te],ignore_index=True);result={}
    for doc,g in df.groupby('text',sort=False):
        ref=parse(doc)[1]
        for i,claim in g.claim.items():
            terms,a=parse(claim);wa=[v[0] for v in terms]
            near=max((j for j in g.index if j!=i),key=lambda j:SequenceMatcher(None,wa,[v[0] for v in parse(g.claim[j])[0]],autojunk=False).ratio(),default=None)
            tb,b=parse(g.claim[near]) if near is not None else ([],[])
            compare=SequenceMatcher(None,wa,[v[0] for v in tb],autojunk=False)
            def touched(atoms,row,bounds):
                rr=[(row[l][1],row[h-1][2]) for l,h in bounds if h>l]
                return [atom for atom in atoms if any(atom.start<end and atom.end>start for start,end in rr)]
            changes=[u for u in compare.get_opcodes() if u[0]!='equal'] if compare.ratio()>.45 else []
            aa=score(touched(a,terms,[(l,h) for _,l,h,k,z in changes]),ref)
            bb=score(touched(b,tb,[(k,z) for _,l,h,k,z in changes]),ref)
            result[i]=np.r_[aa,bb,aa-bb,score(a,ref),score(b,ref)]
    x=np.stack([result[i] for i in df.index])
    np.save(root/'quantity-features.npy',x)
    print('numeric feature matrix',x.shape,'has disputed quantity',int((x[:,0]>0).sum()),flush=True)
if __name__=='__main__':main()
