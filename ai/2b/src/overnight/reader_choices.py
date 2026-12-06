"""Small shared interface for letter choices with the frozen compact language model."""
from pathlib import Path
import json
import re
import string

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from vocabulary import Vocabulary

root=Path(__file__).resolve().parent
bundle=root/'nf4-compact'

def terms(line):
    return {w[:5] for w in re.findall(r'[а-яa-z0-9]{3,}',line.lower().replace('ё','е'))}

def excerpt(text,question):
    windows=[]
    for sentence in re.split(r'(?<=[.!?])\s+|\n+',text):
        tokens=sentence.split()
        if len(tokens)<=30:
            windows.append(sentence.strip())
        else:
            for j in range(0,len(tokens),15):
                windows.append(' '.join(tokens[j:j+30]))
    words=terms(question)
    return max(windows,key=lambda s:len(words & terms(s))/(1+len(s)/400))[:235]

class LetterReader:
    def __init__(self,count):
        self.tok=AutoTokenizer.from_pretrained(bundle/'tokenizer',local_files_only=True)
        self.vocab=Vocabulary(json.loads((bundle/'vocabulary.json').read_text())['ids'],bundle/'tokenizer/tokenizer.json')
        torch.cuda.set_per_process_memory_fraction(.74)
        self.model=Qwen3_5ForCausalLM.from_pretrained(bundle/'runtime-model',dtype=torch.float16,device_map={'':'cuda:0'},
            attn_implementation='sdpa',local_files_only=True).eval()
        self.letters=[]
        for c in string.ascii_uppercase[:count]:
            variants=[self.vocab.encode(self.tok.encode(v,add_special_tokens=False)) for v in (c,' '+c)]
            ids=list({v[0] for v in variants if len(v)==1})
            assert ids,c
            self.letters.append(ids)

    @torch.inference_mode()
    def logits(self,prompt,count):
        messages=[{'role':'user','content':prompt}]
        text=self.tok.apply_chat_template(messages,tokenize=False,enable_thinking=False,add_generation_prompt=True)+'Ответ:'
        seq=self.vocab.encode(self.tok.encode(text,add_special_tokens=False))
        z=self.model(input_ids=torch.tensor([seq],device='cuda'),use_cache=False,logits_to_keep=1).logits[0,-1].float()
        return torch.stack([z[idx].logsumexp(0) for idx in self.letters[:count]])
