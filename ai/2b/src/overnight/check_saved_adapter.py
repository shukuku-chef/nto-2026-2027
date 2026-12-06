from pathlib import Path
import tempfile
import torch
from peft import PeftModel,get_peft_model_state_dict
from safetensors.torch import load_file,save_file
from transformers import Qwen3_5ForCausalLM,Qwen3_5TextConfig
from restricted_reader import adapt_weights
root=Path(__file__).resolve().parent
c=Qwen3_5TextConfig.from_pretrained(root/'nf4-compact/model')
c.num_hidden_layers=1;c.layer_types=['full_attention'];c.vocab_size=128
del c.quantization_config
torch.set_default_dtype(torch.float16)
model=Qwen3_5ForCausalLM(c)
with tempfile.TemporaryDirectory(dir=root/'checks') as tmp:
    path=Path(tmp)
    adapt_weights(root/'kaggle/four-output/four-adapter-0',path)
    state={k:v for k,v in load_file(str(path/'adapter_model.safetensors')).items() if '.layers.0.' in k}
    save_file(state,str(path/'adapter_model.safetensors'),metadata={'format':'pt'})
    wrapped=PeftModel.from_pretrained(model,path,is_trainable=False).eval()
    installed=get_peft_model_state_dict(wrapped,save_embedding_layers=False)
    assert len(state)==6 and set(installed)==set(state)
    assert all(torch.equal(v,installed[k].detach().to(v.dtype)) for k,v in state.items())
    print('all six real LoRA matrices loaded into the text-only layer')
