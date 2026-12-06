"""Package the larger CPU ad reader with durable notebook outputs."""
import base64
import inspect
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import roc_auc_score

from ad14_evaluate import CONFIGS, HERE, accepted_baselines, adjust, preset, rank
from ad14_reader import clean, rows
from ad_cpu_reader import IntegerProjection, PROMPT, score


MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def passes(ids, validation, reference):
    raw = pd.Series(validation, index=ids)
    records = []
    for mask, truths, previous, matched in reference:
        order = np.isin(ids, mask)
        value = raw.loc[mask].to_numpy()
        assert order.sum() == len(mask)
        changes = adjust(previous, value)
        whole = roc_auc_score(truths, previous)
        subset = roc_auc_score(truths[matched], previous[matched])
        records.append({name: [roc_auc_score(truths, candidate) - whole,
                               roc_auc_score(truths[matched], candidate[matched]) - subset]
                        for name, candidate in changes.items()})
    for name in records[0]:
        regular = np.array([record[name] for record in records[:-1]])
        blind = records[-1][name][0]
        print("Paired gain", name, np.round(regular[:, 0], 5), "blind", round(blind, 5), flush=True)
        if (regular[:, 0].mean() >= .003 and regular[:, 0].min() >= -.001
                and regular[:, 1].mean() >= .004 and blind >= 0):
            return True
    return False


def run(audit, baseline_blob):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "x86"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    for decoder in model.model.layers:
        for layer in (decoder.self_attn, decoder.mlp):
            for name, projection in list(layer.named_children()):
                if isinstance(projection, torch.nn.Linear):
                    setattr(layer, name, IntegerProjection(projection))
    train, test = rows()
    valid = train.loc[train.id.isin(audit)]
    assert len(valid) == len(audit) and len(test) == 2209
    val = score(valid, model, tokenizer)
    assert np.isfinite(val).all()
    print("Observed-label validation AUC", roc_auc_score(valid.is_ad, val), flush=True)
    out = Path("/kaggle/working")
    np.savez_compressed(out / "ad_cpu4_validation.npz", ids=valid.id.to_numpy(), raw=val)
    expected = np.load(BytesIO(base64.b64decode(baseline_blob)), allow_pickle=False)
    evidence = [tuple(expected[f"{k}_{i}"] for k in ("ids", "y", "p", "matched")) for i in range(7)]
    if not passes(valid.id.to_numpy(), val, evidence):
        print("Validation threshold not met", flush=True)
        return
    labels = score(test, model, tokenizer)
    assert np.isfinite(labels).all()
    np.savez_compressed(out / "ad_cpu4_all.npz", valid_ids=valid.id.to_numpy(), valid=val,
                        test_ids=test.id.to_numpy(), test=labels)


def reference_blob(audit):
    examples = []
    for _, masking, values in accepted_baselines():
        data = values.loc[values.index.isin(audit)]
        matched = data.type_at_risk & (data.truth.eq(0) | data.masked_positive) if masking != "natural" else np.ones(len(data), bool)
        examples.append((data.index, data.truth, data.accepted, matched))
    manual = pd.read_csv(HERE / "ad_blind_audit.csv").set_index("id")
    examples.append((manual.index, manual.reader, manual.centre, np.ones(len(manual), bool)))
    reference = {f"{name}_{i}": np.asarray(value) for i, tuple_ in enumerate(examples)
                 for name, value in zip(("ids", "y", "p", "matched"), tuple_)}
    buffer = BytesIO()
    np.savez_compressed(buffer, **reference)
    blob = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "BLOB = (\n" + "\n".join("    " + repr(blob[i:i + 1024]) for i in range(0, len(blob), 1024)) + "\n)\n"


def package():
    audit = preset()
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

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers>=4.53,<5', 'accelerate>=1.8'], check=True)
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
import torch
from torch import nn
from torch.ao.nn.quantized.dynamic import Linear as IntegerLinear
from torch.ao.quantization import default_dynamic_qconfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import roc_auc_score
"""
    code = [header, f"MODEL = {MODEL!r}\nPROMPT = {PROMPT!r}\nCONFIGS = {CONFIGS!r}\n",
            *[inspect.getsource(obj) for obj in (rank, adjust, rows, clean, IntegerProjection, score, passes, run)],
            reference_blob(audit), f"run({tuple(audit.tolist())!r}, BLOB)\n"]
    source = "\n".join(code)
    compile(source, "Kaggle CPU comparison", "exec")
    notebook = {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# НТО 850+. Проверка рекламных постов на CPU\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
             "source": source.splitlines(keepends=True)},
        ],
    }
    destination = HERE / "NTO-AD850-Post-CPU.ipynb"
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    package()
