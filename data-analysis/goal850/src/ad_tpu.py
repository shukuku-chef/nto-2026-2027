"""Package the frozen ad-intent check for a standard Colab TPU runtime."""
import inspect
import json
import subprocess
import sys

import numpy as np

from ad14_reader import DEFINITION, clean, rows
from ad14_evaluate import HERE, preset
from colab_artifact import persisted_cell
from ad_cpu_reader import YES_NO_PROMPT
from ad_completion import answers
from ad_kaggle_cpu import passes, reference_blob
from ad14_evaluate import CONFIGS, adjust, rank


def run(audit_ids):
    import os

    os.environ.setdefault("PJRT_DEVICE", "TPU")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_xla[tpu]",
                    "transformers>=4.53,<5", "accelerate>=1.8"], check=True)
    import torch
    import torch_xla
    import torch_xla.runtime as xr
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sklearn.metrics import roc_auc_score

    print("Torch", torch.__version__, "XLA", torch_xla.__version__, "accelerator", xr.device_type(), flush=True)
    assert xr.device_type() == "TPU"
    device = torch_xla.device()
    model_id = "Qwen/Qwen3-4B"
    token = AutoTokenizer.from_pretrained(model_id)
    token.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="eager", low_cpu_mem_usage=True
    ).eval().to(device)
    torch_xla.sync(wait=True)
    labels = [sorted({ids[0] for form in (letter, " " + letter)
                      if len(ids := token.encode(form, add_special_tokens=False)) == 1})
              for letter in ("A", "B")]
    assert all(labels)
    train, test = rows()
    chosen = train.loc[train.id.isin(audit_ids)]
    assert len(chosen) == len(audit_ids) and len(test) == 2209

    @torch.no_grad()
    def read(frame, title):
        prompts = [token.apply_chat_template(
            [{"role": "user", "content": DEFINITION + "\n\nПост:\n" + clean(text)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False
        ) + "Ответ:" for text in frame.text.fillna("")]
        tokens = token(prompts, add_special_tokens=False, verbose=False).input_ids
        max_length = 352
        chunks = [v if len(v) <= max_length else v[:210] + v[-142:] for v in tokens]
        output = np.empty(len(chunks), dtype=np.float32)
        batch_size = 12
        for i in range(0, len(chunks), batch_size):
            part = chunks[i:i + batch_size]
            filled = part + [part[-1]] * (batch_size - len(part))
            x = token.pad({"input_ids": filled}, padding="max_length", max_length=max_length,
                          return_tensors="pt").to(device)
            logits = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            odds = torch.logsumexp(logits[:, labels[0]], dim=1) - torch.logsumexp(logits[:, labels[1]], dim=1)
            output[i:i + len(part)] = odds.cpu().numpy()[:len(part)]
            if i % 240 == 0:
                print(title, i + len(part), "/", len(chunks), flush=True)
        return output

    validation = read(chosen, "validation")
    assert np.isfinite(validation).all()
    print("Observed-label validation AUC", roc_auc_score(chosen.is_ad, validation), flush=True)
    np.savez_compressed("/content/ad_tpu_validation.npz", ids=chosen.id.to_numpy(), raw=validation)
    test_scores = read(test, "test")
    assert np.isfinite(test_scores).all()
    np.savez_compressed("/content/ad_tpu_all.npz", valid_ids=chosen.id.to_numpy(), valid=validation,
                        test_ids=test.id.to_numpy(), test=test_scores)


def package():
    reference = HERE / "NTO-AD850-Post14.ipynb"
    notebook = json.loads(reference.read_text())
    notebook["metadata"]["accelerator"] = "TPU"
    notebook["metadata"].pop("gpuClass", None)
    notebook["metadata"].get("colab", {}).pop("gpuType", None)
    header = """from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np
import pandas as pd
"""
    code = (header + f"\nDEFINITION = {DEFINITION!r}\n\n" + inspect.getsource(rows) + "\n"
            + inspect.getsource(clean) + "\n" + inspect.getsource(run)
            + f"\nrun({tuple(preset().tolist())!r})\n")
    code = persisted_cell(code, ("ad_tpu_all.npz",))
    compile(code, "Colab TPU comparison", "exec")
    cells = [f for f in notebook["cells"] if f["cell_type"] == "code"]
    cells[0]["source"] = code.splitlines(keepends=True)
    if len(cells) > 1:
        cells[1]["source"] = ["from google.colab import files\n", "files.download('/content/ad_tpu_all.npz')\n"]
    markdown = next(f for f in notebook["cells"] if f["cell_type"] == "markdown")
    markdown["source"] = ["# НТО 850+. Проверка рекламных постов на TPU\n"]
    path = HERE / "NTO-AD850-Post-TPU.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n")
    print(path)


def kaggle_run(audit_ids, baseline_blob):
    import torch
    import torch_xla
    import torch_xla.runtime as xr
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sklearn.metrics import roc_auc_score

    print("Torch", torch.__version__, "XLA", torch_xla.__version__, "accelerator", xr.device_type(), flush=True)
    assert xr.device_type() == "TPU"
    device = torch_xla.device()
    model_id = "Qwen/Qwen3-4B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="eager", low_cpu_mem_usage=True
    ).eval().to(device)
    torch_xla.sync(wait=True)
    variants = answers(tokenizer)
    labels = np.array([label for label, _ in variants])
    width = max(len(tokens) for _, tokens in variants)

    @torch.no_grad()
    def read(raw, name):
        prefixes = [tokenizer.apply_chat_template(
            [{"role": "user", "content": YES_NO_PROMPT + "\n" + clean(text)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False
        ) for text in raw]
        limit = 288
        seqs = tokenizer(prefixes, add_special_tokens=False, verbose=False).input_ids
        seqs = [x if len(x) <= limit else x[:180] + x[-108:] for x in seqs]
        result = np.empty((len(seqs), len(variants)), dtype=np.float32)
        size = 4
        for i in range(0, len(seqs), size):
            part = seqs[i:i + size]
            full = part + [part[-1]] * (size - len(part))
            expanded = [p + list(path) for p in full for _, path in variants]
            inputs = tokenizer.pad({"input_ids": expanded}, padding="max_length", max_length=limit + width,
                                   return_tensors="pt").to(device)
            logits = model(**inputs, use_cache=False, logits_to_keep=width + 1).logits.float()
            conditional = logits.log_softmax(dim=2)
            columns = []
            for j, (_, path) in enumerate(variants):
                length = len(path)
                target = torch.tensor(path, device=device).view(1, length, 1).expand(size, -1, -1)
                columns.append(conditional[j::len(variants), -length - 1:-1].gather(2, target).sum(1).ravel())
            result[i:i + len(part)] = torch.stack(columns, dim=1).cpu().numpy()[:len(part)]
            if i % 120 == 0:
                print(name, i + len(part), "/", len(seqs), "seconds", round(time.monotonic() - started, 1), flush=True)
        return logsumexp(result[:, labels == 0], axis=1) - logsumexp(result[:, labels == 1], axis=1)

    started = time.monotonic()
    smoke = read(["Купите новый телефон у нас. По промокоду СЕЗОН скидка 20% до конца недели. Оформите заказ на сайте.",
                  "В пятницу после дождя закрыли старый мост. Движение восстановят после осмотра конструкции."], "smoke")
    print("Controlled scores", smoke.tolist(), flush=True)
    assert np.isfinite(smoke).all() and smoke[0] > smoke[1]
    train, test = rows()
    valid = train.loc[train.id.isin(audit_ids)]
    assert len(valid) == len(audit_ids) and len(test) == 2209
    val = read(valid.text.fillna(""), "validation")
    assert np.isfinite(val).all()
    print("Observed-label validation AUC", roc_auc_score(valid.is_ad, val), flush=True)
    out = Path("/kaggle/working")
    np.savez_compressed(out / "ad_tpu_validation.npz", ids=valid.id.to_numpy(), raw=val)
    reference = np.load(BytesIO(base64.b64decode(baseline_blob)), allow_pickle=False)
    views = [tuple(reference[f"{k}_{i}"] for k in ("ids", "y", "p", "matched")) for i in range(7)]
    if not passes(valid.id.to_numpy(), val, views):
        print("Validation threshold not met", flush=True)
        return
    predictions = read(test.text.fillna(""), "test")
    assert np.isfinite(predictions).all()
    np.savez_compressed(out / "ad_tpu_all.npz", valid_ids=valid.id.to_numpy(), valid=val,
                        test_ids=test.id.to_numpy(), test=predictions)


def kaggle_cell():
    header = """import base64
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import time
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
"""
    ids = preset()
    script = "\n".join([header, f"YES_NO_PROMPT = {YES_NO_PROMPT!r}\nCONFIGS = {CONFIGS!r}",
                        *(inspect.getsource(obj) for obj in (rank, adjust, rows, clean, answers, passes, kaggle_run)),
                        reference_blob(ids), f"kaggle_run({tuple(ids.tolist())!r}, BLOB)"])
    compile(script, "Kaggle TPU advertising comparison", "exec")
    return ("import os, subprocess, sys\n"
            "from pathlib import Path\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch_xla[tpu]', "
            "'transformers>=4.53,<5', 'accelerate>=1.8'], check=True)\n"
            "script = Path('/tmp/nto_ad850_tpu.py')\n"
            f"script.write_text({script!r}, encoding='utf-8')\n"
            "env = dict(os.environ, PJRT_DEVICE='TPU', USE_TF='0', USE_FLAX='0', USE_TORCH='1')\n"
            "subprocess.run([sys.executable, '-u', str(script)], env=env, check=True)\n")


if __name__ == "__main__":
    if "--kaggle" in sys.argv:
        ref = json.loads((HERE / "NTO-AD850-Post-NLI.ipynb").read_text())
        ref["cells"][0]["source"] = ["# НТО 850+. Проверка полных русских ответов на TPU\n"]
        code = kaggle_cell()
        compile(code, "Kaggle TPU notebook", "exec")
        ref["cells"][1]["source"] = code.splitlines(keepends=True)
        path = HERE / "NTO-AD850-Post-TPU-Kaggle.ipynb"
        path.write_text(json.dumps(ref, ensure_ascii=False, indent=2) + "\n")
        print(path)
    else:
        package()
