from functools import lru_cache
from pathlib import Path
import json

class Vocabulary:
    def __init__(self,kept,tokenizer_json):
        self.original=kept
        self.compact={tid:j for j,tid in enumerate(kept)}
        spec=json.loads(Path(tokenizer_json).read_text())
        self.vocab=spec['model']['vocab']
        self.words={i:w for w,i in self.vocab.items()}
        self.parents={}
        for pair in spec['model']['merges']:
            a,b=pair.split(' ',1) if isinstance(pair,str) else pair
            self.parents.setdefault(a+b,(a,b))
    @lru_cache(maxsize=60000)
    def expand(self,i):
        if i in self.compact:return (self.compact[i],)
        word=self.words[i]
        if word not in self.parents:
            return tuple(self.compact[self.vocab[ch]] for ch in word)
        a,b=self.parents[word]
        return self.expand(self.vocab[a])+self.expand(self.vocab[b])
    def encode(self,ids):
        return [v for i in ids for v in self.expand(i)]

