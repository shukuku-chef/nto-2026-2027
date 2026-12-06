"""Parse exact Russian calendar dates written as ordinal words."""

from calendar import monthrange
from datetime import date
import re


MONTH_GENITIVE = dict(zip("января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split(),
                          range(1,13),strict=True))
GENITIVE = "первого второго третьего четвертого пятого шестого седьмого восьмого девятого десятого одиннадцатого двенадцатого тринадцатого четырнадцатого пятнадцатого шестнадцатого семнадцатого восемнадцатого девятнадцатого двадцатого".split()
NOMINATIVE = "первое второе третье четвертое пятое шестое седьмое восьмое девятое десятое одиннадцатое двенадцатое тринадцатое четырнадцатое пятнадцатое шестнадцатое семнадцатое восемнадцатое девятнадцатое двадцатое".split()
ORDINALS = {v:i for forms in (GENITIVE,NOMINATIVE) for i,v in enumerate(forms,1)}
ORDINALS.update({f"двадцать {v}":20+i for forms in (GENITIVE,NOMINATIVE) for i,v in enumerate(forms[:9],1)})
ORDINALS.update({"тридцатого":30,"тридцатое":30,"тридцать первого":31,"тридцать первое":31})
MONTH_PATTERN = "|".join(MONTH_GENITIVE)
ORDINAL_PATTERN = "|".join(sorted(ORDINALS,key=len,reverse=True))
WORD_DATE = re.compile(rf"\b(?P<day>{ORDINAL_PATTERN}|\d{{1,2}}[-‐‑](?:го|е))\s+(?P<month>{MONTH_PATTERN})(?:\s+(?P<year>20\d\d))?\b")
BOUNDARY_DATE = re.compile(rf"\b(?P<edge>перв(?:ый|ого)|последн(?:ий|его))\s+д(?:ень|ня)\s+(?P<month>{MONTH_PATTERN})(?:\s+(?P<year>20\d\d))?\b")
FORWARD_DATE = re.compile(r"планир|намеч|ожида|назнач|состоится|откроется|должн|пройдет")
PAST_DATE = re.compile(r"состоял|прош[ел]|открыли|запусти|заверш|заработал|ввели")


def written_dates(text,published):
    text=text.lower().replace("ё","е")
    for parser in (WORD_DATE,BOUNDARY_DATE):
        for match in parser.finditer(text):
            month=MONTH_GENITIVE[match["month"]]
            explicit_year=match["year"]
            year=int(explicit_year or published.year)
            nearby=text[max(0,match.start()-80):match.end()+80]
            for candidate_year in (year,year-1,year+1) if not explicit_year else (year,):
                if parser is WORD_DATE:
                    wording=" ".join(match["day"].split())
                    day=int(re.match(r"\d+",wording)[0]) if wording[0].isdigit() else ORDINALS[wording]
                else:
                    day=1 if match["edge"].startswith("перв") else monthrange(candidate_year,month)[1]
                try:
                    value=date(candidate_year,month,day)
                except ValueError:
                    continue
                delta=(value-published).days
                if candidate_year==year or candidate_year>year and 0<=delta<185 and FORWARD_DATE.search(nearby) \
                        or candidate_year<year and -185<delta<=0 and PAST_DATE.search(nearby):
                    yield value,match.start(),1
