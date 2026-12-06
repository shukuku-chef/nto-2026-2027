"""Compare how directly the old and new values are supported in their sources."""
from datetime import date
from math import isclose, isfinite
import re

from number_words import mentions
from quantities import dates as date_mentions, factor, numbers, written

words=re.compile(r'[а-яa-z]{3,}')
stops={'сколь','какой','какую','каков','каког','какие','какая','сколо','когда','котор',
       'каком','напиш','укажи','назов','такой','всего','каким','после','перед','какая'}
scale=re.compile(r'^ *(млрд|млн|миллион\w*|миллиард\w*|тыс\w*\.?)')
publication_question=re.compile(r'впервые|написа|публикаци|сообщени|рассказа|объявлен')
comparison_question=re.compile(r'на сколько|насколько|вместе|разниц|во сколько раз')
comparison_text=re.compile(r'больше|меньше|разниц|суммар|вырос|сниз|эконом|прибав|сократ')
unit_rules={
    'руб':r'руб|₽|р\.',
    'чел':r'челове|жител|посетител|пассажир|участник|семей|людей',
    'лет':r'лет\b|летни|летне|года\b|годов\b',
    'дн':r'день\b|дня\b|дней\b|суток\b',
    'км':r'км\b|километр',
    '%':r'%|процент',
    'месяц':r'месяц',
    'час':r'час',
}


def stems(text):
    return {s[:5] for s in words.findall(text.lower().replace('ё','е'))}-stops


def quantity_spans(text,unit):
    numeric=list(mentions(text))
    for m in numbers.finditer(text):
        x=written.get(m[0])
        if x is None:
            x=float(''.join(m[0].split()).replace(',', '.'))
        numeric.append((x,m.start(),m.end()))
    for raw,begin,end in numeric:
        mult=scale.match(text[end:end+22])
        normalized=raw*factor(mult[1] if mult else '')/factor(unit)
        if isfinite(normalized):
            yield normalized,begin,end


def proof_score(value,packet,sources):
    direct=packet['format']=='number'
    if direct:
        try:
            expected=float(value)
        except ValueError:
            return 0.
        if not isfinite(expected):
            return 0.
    else:
        try:
            expected=date.fromisoformat(value)
        except ValueError:
            return 0.
    question=packet['question'].lower()
    query=stems(question)
    if not query:
        return 0.
    required=packet['unit'].lower()
    flavor=next((v for k,v in unit_rules.items() if k in required),None)
    wants_delta=bool(comparison_question.search(question))
    score=0.
    for rank,source in enumerate(sources):
        raw=source['text'].lower().replace('\xa0',' ')
        if direct:
            hits=[(lo,hi) for x,lo,hi in quantity_spans(raw,required)
                  if isclose(expected,x,rel_tol=1e-8,abs_tol=1e-8)]
        else:
            pub=date.fromisoformat(source['date'])
            hits=[(pos,pos+15) for d,pos,kind in date_mentions(raw,pub)
                  if d==expected and (kind in (1,2,3) or kind==0 and publication_question.search(question))]
            hits.extend((m.start(),m.end()) for m in re.finditer(re.escape(value),raw))
        for lo,hi in hits:
            context=raw[max(0,lo-85):hi+85]
            relation=not wants_delta or bool(comparison_text.search(context))
            right=raw[max(0,lo-8):hi+24]
            measure=not flavor or bool(re.search(flavor,right))
            matched=len(stems(context)&query)
            level=.50*min(matched/5,1.)+.30*measure+.12*relation+.08/(1+rank)
            if not measure:
                level*=.45
            if not relation:
                level*=.70
            score=max(score,level)
    return score


def choose_grounded(answer,prior,packet,new_sources,old_sources,is_formula):
    if answer==prior:
        return bool(new_sources)
    inherited=proof_score(prior,packet,old_sources)
    if is_formula:
        return inherited<.70
    proposed=proof_score(answer,packet,new_sources)
    return proposed>=.45 and proposed>=inherited+.035
