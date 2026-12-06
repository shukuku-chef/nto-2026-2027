"""Generate archive questions from annotated events and an observation date."""
from dataclasses import dataclass
from datetime import date
from math import floor
from typing import Literal


@dataclass(frozen=True)
class Event:
    name: str
    day: date
    publication: date
    post_id: int


def elapsed(start: date, end: date, unit: str, rule: str = "full") -> int:
    if end < start:
        raise ValueError("End precedes start")
    days = (end - start).days
    if unit == "days":
        if rule not in {"full", "inclusive"}:
            raise ValueError(rule)
        return days + int(rule == "inclusive")
    if unit not in {"months", "years"}:
        raise ValueError(unit)
    months = (end.year - start.year) * 12 + end.month - start.month
    if rule == "average":
        return floor(days / (365.2425 / 12 if unit == "months" else 365.2425))
    if rule == "boundary":
        return months if unit == "months" else end.year - start.year
    if rule != "full":
        raise ValueError(rule)
    months -= end.day < start.day
    return months if unit == "months" else months // 12


def generate(start: Event, finish: Event | None, asked_at: date, unit: str,
             rule: str = "full", clock: Literal["event", "publication"] = "event",
             endpoint: Literal["event", "explicit", "asof"] = "event",
             phrasing: Literal["from", "between", "separate"] = "from") -> dict:
    if clock not in {"event", "publication"} or endpoint not in {"event", "explicit", "asof"}:
        raise ValueError("Unknown date source or endpoint")
    if start.publication > asked_at or start.day > asked_at:
        raise ValueError("Start was not observable")
    if endpoint != "asof" and (finish is None or max(finish.publication, finish.day) > asked_at):
        raise ValueError("End was not observable")
    first = start.day if clock == "event" else start.publication
    evidence = [start.post_id]
    if endpoint == "asof":
        last = asked_at
        tail = "до даты вопроса"
    else:
        last = finish.day if clock == "event" or endpoint == "explicit" else finish.publication
        tail = f'до {last:%d.%m.%Y}' if endpoint == "explicit" else f'до события «{finish.name}»'
        if endpoint == "event":
            evidence.append(finish.post_id)
    units = {"days": "дней", "months": "месяцев", "years": "лет"}
    qualifier = "полных " if rule == "full" and unit != "days" else ""
    if phrasing == "from":
        question = f'Сколько {qualifier}{units[unit]} прошло от события «{start.name}» {tail}?'
    else:
        first_name = f'событием «{start.name}»'
        if endpoint == "event":
            second_name = f'событием «{finish.name}»'
        elif endpoint == "explicit":
            second_name = f'датой {last:%d.%m.%Y}'
        else:
            second_name = 'датой вопроса'
        if phrasing == "between":
            question = f'Сколько {qualifier}{units[unit]} между {first_name} и {second_name}?'
        elif phrasing == "separate":
            first_name = first_name.replace("событием ", "событие ", 1)
            second_name = second_name.replace("событием ", "событие ", 1).replace("датой ", "дату ", 1)
            question = f'Сколько {qualifier}{units[unit]} отделяет {first_name} и {second_name}?'
        else:
            raise ValueError(phrasing)
    return dict(question=question, asked_at=asked_at.isoformat(), answer_format="number",
                unit=units[unit], answer=str(elapsed(first, last, unit, rule)),
                evidence=" ".join(map(str, dict.fromkeys(evidence))))


if __name__ == "__main__":
    import json
    a = Event("открытие выставки", date(2024, 1, 31), date(2024, 2, 1), 1)
    b = Event("закрытие выставки", date(2024, 3, 1), date(2024, 3, 2), 2)
    print(json.dumps(generate(a, b, date(2024, 3, 5), "months"), ensure_ascii=False))
