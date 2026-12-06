"""Generate arithmetic questions from measured quantities in dated Russian posts."""
import argparse
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from itertools import combinations
import json
from pathlib import Path
import re

MEASURES = {
    'руб': r'руб(?:л\w*)?\.?|₽',
    'км': r'километр\w*|км',
    'кг': r'килограмм\w*|кг',
    'человек': r'челове[кч]\w*|посетител\w*|пассажир\w*|участник\w*|жител\w*',
    '%': r'процент\w*|%',
    'дней': r'дн(?:ей|я)|день|сут(?:ок|ки)',
    'месяцев': r'месяц\w*',
    'часов': r'час\w*',
    'тонн': r'тонн\w*',
    'литров': r'литр\w*',
    'м²': r'кв\.?\s*м\.?|квадратн\w*\s+метр\w*|м²',
}
SCALE = r'млрд\.?|млн\.?|тыс\.?|миллиард\w*|миллион\w*|тысяч\w*'
NUMBER = r'(?<![\w.,])\d+(?:[ \xa0]\d{3}(?!\d))*(?:[.,]\d+)?'
UNITS = '|'.join(f'(?P<u{i}>{pattern})' for i,pattern in enumerate(MEASURES.values()))
QUANTITY = re.compile(r'(?P<value>'+NUMBER+r')\s*(?P<scale>'+SCALE+r')?\s*(?:'+UNITS+r')(?!\w)',re.I)
WORDS = re.compile(r'[а-яa-z]{3,}',re.I)
STOP = set('котор около сообщ более всего всего после прежн тысяч милли рубле рубля рубль число значе публи сообщ город также ранее около среди челов проце до'.split())
def terms(text):
    return {w.lower().replace('ё','е')[:5] for w in WORDS.findall(text)}-STOP

def multiplier(s):
    s=s.lower()
    if s.startswith(('млрд','миллиард')):return Decimal(10)**9
    if s.startswith(('млн','миллион')):return Decimal(10)**6
    if s.startswith(('тыс','тысяч')):return Decimal(1000)
    return Decimal(1)

@dataclass(frozen=True)
class Operand:
    post_id: int
    date: str
    start: int
    end: int
    value: str
    dimension: str
    surface: str
    quote: str
    role: str

def extract(post, asked_at):
    pub=date.fromisoformat(post['date'])
    if pub>date.fromisoformat(asked_at):return []
    text=post['text']
    found=[]
    for m in QUANTITY.finditer(text):
        dim=next(name for i,name in enumerate(MEASURES) if m[f'u{i}'] is not None)
        value=Decimal(re.sub(r'\s','',m['value']).replace(',','.'))*multiplier(m['scale'] or '')
        left=max(0,text.rfind('\n',0,m.start())+1,text.rfind('. ',0,m.start())+2 if '. ' in text[:m.start()] else 0,m.start()-65)
        right=min(len(text),m.end()+65)
        line=text.find('\n',m.end(),right)
        if line>=0:right=line
        quote=text[left:right].strip()
        role=text[left:m.start()]+'…'+text[m.end():right]
        role=re.sub(r'\d+(?:[.,]\d+)?','…',' '.join(role.split())).strip()
        if len(terms(role))<2:continue
        found.append(Operand(int(post['id']),post['date'],*m.span(),str(value),dim,m[0],quote,role))
    return found

def pairs(facts):
    """The caller supplies posts for one story. Cross-post pairs need a shared subject."""
    for a,b in combinations(facts,2):
        if a.dimension!=b.dimension or a.role==b.role:continue
        if a.post_id==b.post_id:
            if abs(a.start-b.start)>520:continue
        elif len(terms(a.role)&terms(b.role))<2:continue
        yield (a,b) if (a.date,a.post_id,a.start)<=(b.date,b.post_id,b.start) else (b,a)

def calculate(op,a,b):
    x,y=Decimal(a.value),Decimal(b.value)
    if a.dimension!=b.dimension:raise ValueError('incompatible units')
    if op=='sum': return x+y
    if op=='abs_diff':return abs(x-y)
    if op=='signed_diff':return x-y
    if op=='ratio':return x/y if y else None
    if op=='increase':return 100*(y-x)/x if x else None
    raise ValueError(op)

def generate(op,a,b,asked_at):
    if any(date.fromisoformat(x.date)>date.fromisoformat(asked_at) for x in (a,b)):return None
    if op=='increase':
        if a.date>b.date:return None
        if a.date==b.date:
            if a.post_id!=b.post_id or a.start>=b.start:return None
            before_after=r'\b(?:с|от)\s+'+re.escape(a.surface)+r'.{0,55}?\bдо\s+'+re.escape(b.surface)
            if not re.search(before_after,a.quote,re.I|re.S):return None
        elif len(terms(a.role)&terms(b.role))<3:return None
    if op=='sum' and a.dimension=='%':return None
    val=calculate(op,a,b)
    if val is None:return None
    instructions={
        'sum':'Чему равна сумма двух указанных величин?',
        'abs_diff':'На сколько отличаются эти две величины?',
        'signed_diff':'Что получится, если из первой величины вычесть вторую?',
        'ratio':'Чему равно отношение первой величины ко второй?',
        'increase':'На сколько процентов изменилась величина от первого значения ко второму?',
    }
    unit='%' if op=='increase' else 'раз' if op=='ratio' else 'п. п.' if op in ('abs_diff','signed_diff') and a.dimension=='%' else a.dimension
    question=f'{instructions[op]} Первая упомянута {a.date} в отрывке «{a.role}», вторая {b.date} в отрывке «{b.role}».'
    return dict(question=question,asked_at=asked_at,answer_format='number',unit=unit,answer=format(val.normalize(),'f') if val else '0',
                evidence=list(dict.fromkeys([a.post_id,b.post_id])),op=op,operands=[asdict(a),asdict(b)])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--per-operation',type=int,default=2)
    args=parser.parse_args()
    with args.input.open() as inp,args.output.open('w') as out:
        for line in inp:
            story=json.loads(line)
            facts=[a for post in story['posts'] for a in extract(post,story['asked_at'])]
            done={s:0 for s in ('sum','abs_diff','signed_diff','ratio','increase')}
            for a,b in pairs(facts):
                for op in done:
                    if done[op]>=args.per_operation:continue
                    item=generate(op,a,b,story['asked_at'])
                    if item:
                        out.write(json.dumps(item,ensure_ascii=False)+'\n')
                        done[op]+=1
                if all(n>=args.per_operation for n in done.values()):break

if __name__=='__main__':main()
