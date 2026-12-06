from pathlib import Path
import torch
from transformers import AutoModel,AutoTokenizer,BitsAndBytesConfig,Qwen3_5ForConditionalGeneration
root=Path(__file__).resolve().parent
src=root/'qwen-source'
target=root/'qwen-nf4'
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
model=Qwen3_5ForConditionalGeneration.from_pretrained(src,local_files_only=True,dtype=torch.float16,attn_implementation='sdpa',quantization_config=quant,device_map={'':'cuda:0'})
model.save_pretrained(target)
AutoTokenizer.from_pretrained(src,local_files_only=True).save_pretrained(target)
del model
torch.cuda.empty_cache()
e5=root/'e5-source'
model=AutoModel.from_pretrained(e5,local_files_only=True,dtype=torch.float16)
model.save_pretrained(root/'e5-fp16')
AutoTokenizer.from_pretrained(e5,local_files_only=True).save_pretrained(root/'e5-fp16')
