"""Verify that proposed operands appear in the cited publications."""
from datetime import date
from math import isclose, isfinite
import re

from number_words import mentions
from quantities import dates as date_mentions, factor, numbers, written

formula = re.compile(r'(days|months|years|diff|sum|ratio|increase)\(([^,()]{1,30}),([^,()]{1,30})\)')
scale = re.compile(r'^ *(млрд|млн|миллион\w*|миллиард\w*|тыс\w*\.?)')
roles = {
    'days': r'дн|сут',
    'months': r'месяц',
    'years': r'лет|год',
    'diff': r'на сколько|насколько|разниц|вычест|прибавк|сэконом',
    'sum': r'сумм|всего|вместе|слож',
    'ratio': r'во сколько раз|отношен',
    'increase': r'на сколько|насколько|прирост|процент|увелич|сниз',
}


def published_date(value, packet, sources):
    if value.startswith('@'):
        index=value[1:]
        if not index.isdigit() or not 1<=int(index)<=len(packet['posts']):
            return False
        return packet['posts'][int(index)-1]['id'] in sources
    try:
        target=date.fromisoformat(value)
    except ValueError:
        return False
    for source in sources.values():
        published=date.fromisoformat(source['date'])
        text=source['text'].lower()
        if value in text or any(d==target for d,_,_ in date_mentions(text,published)):
            return True
    return False


def contains_number(value, unit, sources):
    try:
        target=float(value)
    except ValueError:
        return False
    if not isfinite(target):
        return False
    norm=factor(unit)
    for src in sources.values():
        text=src['text'].lower().replace('\xa0',' ')
        spans=list(mentions(text))
        for m in numbers.finditer(text):
            number=written.get(m[0])
            if number is None:
                number=float(''.join(m[0].split()).replace(',', '.'))
            spans.append((number,m.start(),m.end()))
        for n,start,end in spans:
            multiplier=scale.match(text[end:end+22])
            choices=(n,n*factor(multiplier[1] if multiplier else '')/norm)
            if any(isclose(v,target,rel_tol=1e-8,abs_tol=1e-9) for v in choices):
                return True
    return False


def verify_formula(text, packet, refs):
    sources={src['id']:src for src in packet['posts'] if str(src['id']) in refs}
    if not sources:
        return False
    for line in reversed(text.splitlines()):
        raw,bar,_=line.strip().strip('`*').partition('|')
        if not bar:
            continue
        expr=re.sub(r'^ответ\s*[:=]\s*','',raw.strip(),flags=re.I).strip('`* ').lower()
        match=formula.fullmatch(expr.replace('−','-'))
        if not match:
            continue
        op,a,b=map(str.strip,match.groups())
        clue=packet['unit'] if op in ('days','months','years') else packet['question'].lower()
        if not re.search(roles[op],clue):
            return False
        if op in ('days','months','years'):
            return all(published_date(x,packet,sources) for x in (a,b))
        return all(contains_number(x,packet['unit'],sources) for x in (a,b))
    return False
