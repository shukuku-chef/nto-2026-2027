"""Load the local compact archive reader for supervised adaptation."""
import json

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

from vocabulary import Vocabulary


def load_reader(folder, adapter, seed, *, train):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_per_process_memory_fraction(.76)
    tokenizer_path=folder/'tokenizer'
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    ids=json.loads((folder/'vocabulary.json').read_text())['ids']
    vocabulary=Vocabulary(ids,tokenizer_path/'tokenizer.json')
    model=Qwen3_5ForCausalLM.from_pretrained(folder/'runtime-model',dtype=torch.float16,
          device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True)
    model.config.use_cache=False
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
                                         gradient_checkpointing_kwargs={'use_reentrant':False})
    return PeftModel.from_pretrained(model,adapter,is_trainable=train),tokenizer,vocabulary
