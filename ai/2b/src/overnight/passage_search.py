"""Retrieve complete posts by matching their individual passages."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from compare import read, score

root = Path(__file__).resolve().parent
data = root / 'data'
train,test = [read(data/f'{s}.csv') for s in ('train','test')]
questions = pd.concat([train,test])
corpus = pd.read_parquet(data/'corpus.parquet',columns=['post_id','date'])
old = np.load(root.parent/'retrieval-candidates.npz')['idx']
pieces = np.load(root/'passage-offsets.npy',mmap_mode='r')
frag = np.load(root/'passage-embeddings.npy',mmap_mode='r')
whole = np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
assert len(whole) == len(questions)+len(corpus)
assert len(frag) == len(questions)+len(pieces)
prior = json.loads((root/'checks/planned-search-lists.json').read_text())


def run():
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.34)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    queries = torch.tensor(frag[:len(questions)],device=device,dtype=dtype)
    chunks = torch.tensor(frag[len(questions):],device=device,dtype=dtype)
    article = torch.tensor(whole[len(questions):],device=device,dtype=dtype)
    article_queries = torch.tensor(whole[:len(questions)],device=device,dtype=dtype)
    owners = torch.tensor(pieces[:,0].copy(),device=device,dtype=torch.long)
    publication = pd.to_datetime(corpus.date).to_numpy(dtype='datetime64[D]').astype('int64')
    publication = torch.tensor(publication,device=device)
    asked = pd.to_datetime(questions.asked_at).to_numpy(dtype='datetime64[D]').astype('int64')
    asked = torch.tensor(asked,device=device)
    post_ids = corpus.post_id.to_numpy()
    gold = score.load_gold([str(data/'train.csv')])
    lists = {}
    summary = np.zeros(5,dtype='int32')
    chunk_count = torch.bincount(owners,minlength=len(corpus))
    with torch.inference_mode():
        for start in range(0,len(questions),24):
            s = slice(start,min(start+24,len(questions)))
            fragments = queries[s] @ chunks.T
            raw = article_queries[s] @ article.T
            ids = owners.expand(len(raw),-1)
            per_doc = torch.full_like(raw,-1)
            per_doc.scatter_reduce_(1,ids,fragments,reduce='amax',include_self=True)
            best = torch.maximum(per_doc,raw-.015)
            mix = .55*best+.45*raw
            mask = publication[None,:] > asked[s,None]
            fusion = mix.masked_fill(mask,-torch.inf).topk(35,dim=1).indices.cpu().numpy()
            strict = per_doc.masked_fill(mask | (chunk_count[None,:]==0),-torch.inf)
            direct = strict.topk(28,dim=1).indices.cpu().numpy()
            for j,(combined,only) in enumerate(zip(fusion,direct)):
                i,jid=start+j,questions.index[start+j]
                a,b=[list(map(int,post_ids[ix])) for ix in (combined,only)]
                shortlist = list(dict.fromkeys([p for pair in zip(a,b) for p in pair]+a[len(b):]))[:40]
                lists[jid] = {'rank':shortlist,'lists':[a,b]}
                if i < len(train) and gold[i]['_G']:
                    g=set(gold[i]['_G'])
                    exact={int(post_ids[k]) for k in old[i] if k>=0}
                    earlier = exact|set(prior[jid]['rank'])
                    fresh = set(shortlist)
                    summary += [bool(g&exact),bool(g&earlier),bool(g&fresh),
                                bool(g&(earlier|fresh)),bool(g&fresh and not g&earlier)]
    assert len(lists) == len(questions)
    (root/'checks/passage-search-lists.json').write_text(json.dumps(lists))
    print('Evidence recall, raw / + rewrites / passage / union / new:',summary.tolist(),flush=True)


if __name__ == '__main__':
    run()
