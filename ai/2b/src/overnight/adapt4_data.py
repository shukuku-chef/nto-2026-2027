"""Common prompt and answer parser for the trained four-billion-parameter reader."""
import re

SYSTEM=('Ответь по городским новостям на дату вопроса. Учитывай только сообщения из архива. '
        'Намерение ещё не означает исполнение. Для числа используй нужную единицу. '
        'Запиши ответ и через вертикальную черту номера подтверждающих постов. '
        'Для статуса используй done, promised, postponed или cancelled, для да/нет yes или no, '
        'для выбора букву a–d, для даты YYYY-MM-DD. Если сведений нет, пиши no_info.')
def terms(s):
    return {w[:5] for w in re.findall(r'\w{3,}',s.lower())}
def prompt(r,posts,choices):
    query=terms(r.question)
    snippets=[]
    for k,(date,text) in enumerate(posts,1):
        if len(text)>750:
            sentences=re.split(r'(?<=[.!?])\s+|\n+',text)
            take=sorted(sorted(range(len(sentences)),key=lambda i:-len(query&terms(sentences[i])))[:3])
            text=' '.join(sentences[i] for i in take)[:820]
        snippets.append(f'[{k}] {date}. {text}')
    tail=('\nВозможные значения: '+', '.join(choices)+'. Можно дать другой ответ.') if choices else ''
    user=f'{r.asked_at}. {r.question}\n{r.options} {r.unit}\n'+'\n'.join(snippets)+tail
    return [{'role':'system','content':SYSTEM},{'role':'user','content':user}]
def parse(raw,r,ids,fallback,valid):
    text=raw.split('</think>')[-1].strip()
    first,_,rest=text.partition('|')
    answer=first.strip(' \t\r\n"*`').lower()
    if r.answer_format=='number':answer=answer.replace(',','.')
    if not valid(answer,r.answer_format):answer=fallback
    chosen=[ids[int(n)-1] for n in re.findall(r'\b[1-5]\b',rest) if int(n)<=len(ids)]
    return answer,' '.join(dict.fromkeys(chosen+ids))
