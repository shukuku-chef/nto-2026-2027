"""Build a text-only vocabulary using the official archive and training questions."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from adapt4_data import SYSTEM

import os
root=Path(os.environ.get('NTO_VOCAB_ROOT',Path(__file__).resolve().parent))
destination=root/'nf4-compact'
destination.mkdir(exist_ok=True)
tokenizer=Tokenizer.from_file(str(Path(os.environ.get('NTO_TOKENIZER',destination/'tokenizer/tokenizer.json'))))
config=json.loads((Path(os.environ.get('NTO_TOKENIZER',destination/'tokenizer/tokenizer.json'))).read_text())
vocab=config['model']['vocab']
counts=np.zeros(max(vocab.values())+1,dtype=np.int64)
def count(texts):
    for i in range(0,len(texts),96):
        batch=tokenizer.encode_batch(texts[i:i+96],add_special_tokens=False)
        ids=[t for seq in batch for t in seq.ids if t<len(counts)]
        counts[:]+=np.bincount(ids,minlength=len(counts))
parquet=pq.ParquetFile(root/'data/corpus.parquet')
for batch in parquet.iter_batches(columns=['text'],batch_size=1800):
    count([v or '' for v in batch.column(0).to_pylist()])
train=pd.read_csv(root/'data/train.csv',dtype=str,keep_default_na=False)
count((train.question+' '+train.options+' '+train.unit).tolist())
forced={n for word,n in vocab.items() if len(word)==1}
forced.update(v['id'] for v in config['added_tokens'])
for text in ['<|im_start|>system\n','<|im_start|>user\n','<|im_start|>assistant\n<think>\n\n</think>\n\n',
             'Возможные значения: 1, 2. Можно дать другой ответ.',SYSTEM,'1234567890.-| []: abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ',
             'done promised postponed cancelled no_info yes no skip']:
    forced.update(tokenizer.encode(text,add_special_tokens=False).ids)
# Each output starts a new completion. BPE tokenizes "no" and " no" differently.
for word in ("yes", "no", "done", "promised", "postponed", "cancelled", "no_info", "skip", "a", "b", "c", "d"):
    for prefix in ("", " ", "\n"):
        forced.update(tokenizer.encode(prefix + word + "|1 2",add_special_tokens=False).ids)
seen=np.flatnonzero(counts)
ranked=seen[np.argsort(-counts[seen],kind='stable')]
ids=sorted(forced|set(ranked[:26000].tolist()))
coverage=float(counts[[i for i in ids if i<len(counts)]].sum()/counts.sum())
out={'ids':ids,'keep_fp16':sorted(forced),'corpus_coverage':coverage,'train_questions':len(train),'corpus_posts':parquet.metadata.num_rows,'observed_ids':len(seen)}
(Path(sys.argv[1]) if len(sys.argv)>1 else destination/'vocabulary.json').write_text(json.dumps(out))
print(len(ids),len(forced),coverage,flush=True)
