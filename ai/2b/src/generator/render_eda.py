"""Render aggregate Kaggle results without opening any questions or publications."""
import argparse
import json
from pathlib import Path


def write_report(source, target):
    d = json.loads(source.read_text())
    lines = ["# Разбор текущего OOF", "", f"Официальный S на {d['total']['n']} вопросах из {d['total']['stories']} сюжетов — {d['total']['S']:.3f}.",
             "", "Потери в трёх последних столбцах выражены в баллах общего S. В сумме по всем строкам они дают разрыв до 100. Ошибочный ответ включает штраф. При правильном ответе без нужной ссылки отдельно учитывается снижение балла за обоснование.",
             "", "|Группа|Вопросы|Сюжеты|S группы|Ошибочный ответ|Нет обоснования|Потери AP@5|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    def loss(item):
        v=item[1];return v["wrong_points"]+v["grounding_points"]+v["ap_points"]
    for k,v in sorted(d["strata"].items(),key=loss,reverse=True):
        lines.append(f"|{k}|{v['n']}|{v['stories']}|{v['S']:.2f}|{v['wrong_points']:.3f}|{v['grounding_points']:.3f}|{v['ap_points']:.3f}|")
    t=d["temporal"]
    lines.extend(["","## Дата вопроса и повторные формулировки","",
        f"Внутри одного сюжета и одной формулировки найдено {t['pairs']} соседних пар с разными датами. У {t['answer_changes']} пар меняется ответ, у {t['evidence_changes']} — набор подтверждающих постов.",
        f"В test точно повторяют формулировку из train {d['exact_question_overlap']} из 400 строк. После замены чисел и текста в кавычках — {d['shape_overlap']}. Совпадение формы само по себе не даёт ответ по новому сюжету.",
        "","## Проверка реконструкции формулировок",""])
    g=d["template_recovery"]
    lines.append(f"В примерах {g['annotated_types']} кодов типа. Из примеров разных сюжетов получено {g['patterns']} воспроизводимых шаблонов. На тесте с ними совпало {g['test_matched']} формулировок.")
    lines.extend(["","|Уровень|Вопросы|Совпали с шаблоном другого сюжета|Есть известный тип|Из них шаблон сработал|Правильный тип|","|---|---:|---:|---:|---:|---:|"])
    for k,v in sorted(g["train_by_level"].items()):
        lines.append(f"|{k}|{v['rows']}|{v.get('matched',0)}|{v.get('annotated',0)}|{v.get('annotated_matched',0)}|{v.get('correct_type',0)}|")
    lines.extend(["","[Исходные агрегаты](generator-eda.json)"])
    target.write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("target",type=Path)
    args=parser.parse_args()
    write_report(args.source,args.target)
