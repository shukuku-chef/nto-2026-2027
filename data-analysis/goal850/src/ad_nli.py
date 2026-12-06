"""Package a multilingual entailment model for an independent advertising check."""
import base64
import inspect
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ad14_evaluate import CONFIGS, HERE, adjust, preset, rank
from ad14_reader import clean, rows
from ad_kaggle_cpu import passes, reference_blob


MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
HYPOTHESES = (
    "Публикация содержит рекламу товара, услуги, компании, мероприятия или стороннего канала.",
    "Автор призывает читателя что-то купить, заказать, зарегистрироваться или подписаться на продвигаемый канал.",
    "Это независимая новость, отзыв или редакционная публикация без рекламного предложения.",
)


@torch.inference_mode()
def score(frame, model, tokenizer, name):
    labels = {v.casefold(): int(i) for i, v in model.config.id2label.items()}
    entailment, contradiction = labels["entailment"], labels["contradiction"]
    shortened = [s if len(s) <= 1350 else s[:790] + " … " + s[-550:]
                 for s in frame.text.fillna("").map(clean)]
    output = np.empty((len(shortened), len(HYPOTHESES)), dtype=np.float32)
    order = sorted(range(len(shortened)), key=lambda i: len(shortened[i]))
    started = time.monotonic()
    for i in range(0, len(shortened), 12):
        indexes = order[i:i + 12]
        query = [shortened[k] for k in indexes for _ in HYPOTHESES]
        description = list(HYPOTHESES) * len(indexes)
        batch = tokenizer(query, description, padding=True, truncation="only_first", max_length=264,
                          return_tensors="pt")
        logits = model(**batch).logits.float()
        contrast = (logits[:, entailment] - logits[:, contradiction]).numpy()
        output[indexes] = contrast.reshape(len(indexes), len(HYPOTHESES))
        if i % 120 == 0:
            print(name, i + len(indexes), "/", len(shortened), "seconds", round(time.monotonic() - started, 1), flush=True)
    return output @ np.array([.56, .28, -.16], dtype=np.float32)


def run(audit, baseline_blob):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "x86"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    train, test = rows()
    valid = train.loc[train.id.isin(audit)]
    assert len(valid) == len(audit) and len(test) == 2209
    val = score(valid, model, tokenizer, "validation")
    assert np.isfinite(val).all()
    print("Observed-label validation AUC", roc_auc_score(valid.is_ad, val), flush=True)
    out = Path("/kaggle/working")
    np.savez_compressed(out / "ad_nli_validation.npz", ids=valid.id.to_numpy(), raw=val)
    reference = np.load(BytesIO(base64.b64decode(baseline_blob)), allow_pickle=False)
    views = [tuple(reference[f"{k}_{i}"] for k in ("ids", "y", "p", "matched")) for i in range(7)]
    if not passes(valid.id.to_numpy(), val, views):
        print("Validation threshold not met", flush=True)
        return
    candidate = score(test, model, tokenizer, "test")
    assert np.isfinite(candidate).all()
    np.savez_compressed(out / "ad_nli_all.npz", valid_ids=valid.id.to_numpy(), valid=val,
                        test_ids=test.id.to_numpy(), test=candidate)


def package():
    header = """from hashlib import sha256
from io import BytesIO
from pathlib import Path
import base64
import re
import subprocess
import sys
import time
from urllib.request import urlopen
from zipfile import ZipFile

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers>=4.53,<5', 'sentencepiece'], check=True)
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
"""
    ids = preset()
    blocks = [header, f"MODEL = {MODEL!r}\nHYPOTHESES = {HYPOTHESES!r}\nCONFIGS = {CONFIGS!r}\n",
              *[inspect.getsource(obj) for obj in (rank, adjust, rows, clean, score, passes, run)],
              reference_blob(ids), f"run({tuple(ids.tolist())!r}, BLOB)\n"]
    code = "\n".join(blocks)
    compile(code, "Kaggle multilingual entailment", "exec")
    reference = json.loads((HERE / "NTO-AD850-Post-CPU.ipynb").read_text())
    reference["cells"][0]["source"] = ["# НТО 850+. Проверка рекламного намерения через языковой вывод\n"]
    reference["cells"][1]["source"] = code.splitlines(keepends=True)
    path = HERE / "NTO-AD850-Post-NLI.ipynb"
    path.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    package()
