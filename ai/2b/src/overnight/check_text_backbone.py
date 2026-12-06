"""Test the compact text checkpoint loader and adapter mapping on a single real layer."""
import json
from pathlib import Path
import tempfile
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3_5ForCausalLM,Qwen3_5TextConfig
from peft import get_peft_model,LoraConfig,prepare_model_for_kbit_training
from vocabulary import Vocabulary

root=Path(__file__).resolve().parent
original=root.parent/'qwen-nf4'
cfg=json.loads((original/'config.json').read_text())
keep=json.loads((root/'nf4-compact/vocabulary.json').read_text())['ids']
vocab=Vocabulary(keep,root/'nf4-compact/tokenizer/tokenizer.json')
conf=Qwen3_5TextConfig.from_dict(cfg['text_config'])
layer=conf.layer_types.index('full_attention')
conf.layer_types=['full_attention'];conf.num_hidden_layers=1
conf.vocab_size=len(keep);conf.tie_word_embeddings=True
conf.quantization_config=cfg['quantization_config']
conf.architectures=['Qwen3_5ForCausalLM']
conf.eos_token_id=1;conf.bos_token_id=0;conf.pad_token_id=1
with tempfile.TemporaryDirectory(dir=root/'checks') as temp:
    temp=Path(temp);conf.save_pretrained(temp)
    state={}
    with safe_open(original/'model.safetensors',framework='pt') as f:
        for k in f.keys():
            if k.startswith(f'model.language_model.layers.{layer}.'):
                state[k.replace(f'model.language_model.layers.{layer}.','model.layers.0.')]=f.get_tensor(k)
            elif k=='model.language_model.norm.weight':state['model.norm.weight']=f.get_tensor(k)
            elif k=='model.language_model.embed_tokens.weight':
                t=f.get_slice(k)
                # Read only a small test embedding table; the pooled values are unimportant to this smoke test.
                state['model.embed_tokens.weight']=t[:len(keep)]
    save_file(state,str(temp/'model.safetensors'),metadata={'format':'pt'})
    del state
    m=Qwen3_5ForCausalLM.from_pretrained(temp,device_map={'':'cuda:0'},dtype=torch.float16,attn_implementation='sdpa')
    assert m.get_input_embeddings().weight.data_ptr()==m.get_output_embeddings().weight.data_ptr()
    m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=False)
    m=get_peft_model(m,LoraConfig(r=8,lora_alpha=16,target_modules=['gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM')).eval()
    assert any('base_model.model.model.layers.0.mlp.down_proj.lora_A' in n for n,_ in m.named_parameters())
    ids=torch.tensor([[4,5,6]],device='cuda')
    with torch.inference_mode():x=m.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=2,pad_token_id=1)
    assert x.shape==(1,5)
    print('one-layer NF4 model, tied embeddings and MLP adapter OK',flush=True)
