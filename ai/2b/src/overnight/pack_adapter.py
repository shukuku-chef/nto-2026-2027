"""Write the trained MLP LoRA tensors using llama.cpp's GGUF adapter format."""
import argparse
import json
from pathlib import Path
import re
import sys
import numpy as np
from safetensors.torch import load_file

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'gguf-tools'))
import gguf
parser=argparse.ArgumentParser()
parser.add_argument('adapter',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
cfg=json.loads((args.adapter/'adapter_config.json').read_text())
assert cfg['peft_type']=='LORA' and not cfg.get('use_dora') and not cfg.get('use_rslora')
state=load_file(str(args.adapter/'adapter_model.safetensors'))
base=gguf.GGUFReader(str(next((here/'gguf').glob('Qwen*.gguf'))))
shapes={t.name:tuple(t.shape.tolist()) for t in base.tensors}
arch=base.fields['general.architecture'].contents()
writer=gguf.GGUFWriter(str(args.output),arch)
writer.add_type(gguf.GGUFType.ADAPTER)
writer.add_string(gguf.Keys.Adapter.TYPE,'lora')
writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA,float(cfg['lora_alpha']))
pairs={}
for name,tensor in state.items():
    match=re.fullmatch(r'base_model\.model\.model\.language_model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.lora_([AB])\.weight',name)
    if not match:raise ValueError('Unexpected parameter '+name)
    block,layer,side=match.groups()
    dest=f'blk.{block}.ffn_{layer}.weight'
    inp,out=shapes[dest]
    expected=(cfg['r'],inp) if side=='A' else (out,cfg['r'])
    assert tuple(tensor.shape)==expected
    writer.add_tensor(dest+'.lora_'+side.lower(),tensor.half().numpy())
    pairs.setdefault(dest,set()).add(side)
assert pairs and all(s=={'A','B'} for s in pairs.values())
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
