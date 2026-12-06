"""Validate one prediction file against official task files and compute its digest."""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader=csv.DictReader(stream,strict=True)
        rows=list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f'Нарушена структура строк в {path.name}')
        return reader.fieldnames,rows

def validate(stage,path):
    data=ROOT/stage/'data'
    header,rows=read_csv(path)
    example,sample=read_csv(data/'sample_submission.csv')
    _,questions=read_csv(data/'test.csv')
    if header!=example:
        raise ValueError(f'Столбцы {header}, ожидаются {example}')
    key=example[0]
    ids=[r[key] for r in rows]
    if ids!=[r[key] for r in sample] or len(set(ids))!=len(ids):
        raise ValueError('Нарушен порядок sample или повторён идентификатор')
    if set(ids)!={r[key] for r in questions} or len(rows)!=len(questions):
        raise ValueError('Набор строк не совпадает с test')
    if stage=='2a':
        if any(r['label'] not in {'supported','contradicted','not_stated'} for r in rows):
            raise ValueError('Неизвестная метка')
    else:
        import pyarrow.parquet as pq
        sys.dont_write_bytecode=True
        spec=importlib.util.spec_from_file_location('official_validator',data/'submission.py')
        official=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        meta=pq.read_table(data/'corpus.parquet',columns=['post_id','date']).to_pydict()
        dates={i:d.isoformat() for i,d in zip(meta['post_id'],meta['date'])}
        errors=official.validate_rows(rows,questions,dates)
        if errors:raise ValueError(errors[:3])
        asked={q[key]:q['asked_at'] for q in questions}
        for r in rows:
            posts=[int(s) for s in r['evidence'].split()]
            if len(set(posts))!=len(posts) or any(dates[i]>asked[r[key]] for i in posts):
                raise ValueError('Повторное или более позднее доказательство')
    print(stage,path.name,len(rows),'SHA256',hashlib.sha256(path.read_bytes()).hexdigest())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['2a','2b'])
    parser.add_argument('csv',type=Path)
    args=parser.parse_args()
    validate(args.stage,args.csv)
