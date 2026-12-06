"""Run an independent ad-intent pilot with a public model on the local CPU."""
import argparse
from hashlib import file_digest
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch import nn
from torch.ao.nn.quantized.dynamic import Linear as IntegerLinear
from torch.ao.quantization import default_dynamic_qconfig

from ad14_evaluate import BENCH, HERE, ROOT, accepted_baselines, adjust
from ad14_reader import clean


PROMPT = """Что делает пост? Выбери одну букву.
A — продвигает товар, услугу, коммерческое мероприятие, бренд или сторонний канал.
B — новость, отзыв, сообщение или мнение без продвижения.
Ссылка или упоминание компании сами по себе не доказывают рекламу. Призыв оформить заказ,
рекламная интеграция, акция или приглашение подписаться на продвигаемый канал указывают на A.
Пост:"""
YES_NO_PROMPT = """Определи, продвигает ли автор поста товар, бренд, услугу, платное мероприятие или сторонний канал.
Призывы купить, записаться, подписаться на продвигаемый канал, промокоды и рекламные интеграции считаются продвижением.
Само упоминание бренда в новости или независимом отзыве продвижением не считается.
Ответь одним словом «Да» или «Нет».

Пост:"""
WEIGHTS_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"


class IntegerProjection(nn.Module):
    def __init__(self, source):
        super().__init__()
        source.qconfig = default_dynamic_qconfig
        self.linear = IntegerLinear.from_float(source.float())

    def forward(self, value):
        return self.linear(value.float()).to(value.dtype)


def pilot():
    rng = np.random.default_rng(411058)
    cases = [pd.read_csv(BENCH / f"{name}_native.csv") for name in ("random", "future")]
    selected = []
    for frame in cases:
        target = frame.type_at_risk & (frame.truth.eq(0) | frame.masked_positive)
        selected.extend(rng.choice(frame.loc[target, "id"], size=135, replace=False))
        selected.extend(rng.choice(frame.loc[~target, "id"], size=100, replace=False))
    blind = pd.read_csv(HERE / "ad_blind_audit.csv").id
    return np.unique(np.r_[selected, blind])


@torch.inference_mode()
def score(frame, model, tokenizer, prompt=PROMPT, choices_=(('A',), ('B',)), prefix="Ответ:"):
    messages = [tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt + "\n" + clean(text)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False
    ) + prefix for text in frame.text.fillna("")]
    tokens = tokenizer(messages, add_special_tokens=False, verbose=False).input_ids
    tokens = [s if len(s) <= 228 else s[:150] + s[-78:] for s in tokens]
    choices = [sorted({ids[0] for word in group for form in (word, " " + word)
                       if len(ids := tokenizer.encode(form, add_special_tokens=False)) == 1})
               for group in choices_]
    assert all(choices) and not set(choices[0]).intersection(choices[1])
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    result = np.empty(len(tokens), dtype=np.float32)
    started = time.monotonic()
    for i in range(0, len(tokens), 8):
        ids = order[i:i + 8]
        x = tokenizer.pad({"input_ids": [tokens[k] for k in ids]}, return_tensors="pt")
        raw = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        result[ids] = (torch.logsumexp(raw[:, choices[0]], dim=1) - torch.logsumexp(raw[:, choices[1]], dim=1)).numpy()
        if i % 80 == 0:
            print(len(ids) + i, "/", len(tokens), "seconds", round(time.monotonic() - started, 1), flush=True)
    return result


def measure(reader):
    blind = pd.read_csv(HERE / "ad_blind_audit.csv").rename(columns={"reader": "truth"}).set_index("id")
    records = []
    plans = [*accepted_baselines(), ("manual", "manual", blind.rename(columns={"centre": "accepted"}))]
    for name, scenario, frame in plans:
        both = frame.join(reader, how="inner", validate="one_to_one")
        prior = both.accepted
        old = roc_auc_score(both.truth, prior)
        for name_, p in adjust(prior, both.raw).items():
            records.append(dict(window=name, scenario=scenario, rows=len(both), rule=name_,
                                initial=old, combined=roc_auc_score(both.truth, p)))
    report = pd.DataFrame(records)
    report["gain"] = report.combined - report.initial
    report.to_csv(HERE / "ad_cpu_cv.csv", index=False)
    print(report.round(5).to_string(index=False), flush=True)


def main(path, words=False):
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    with (path / "model.safetensors").open("rb") as weights:
        assert file_digest(weights, "sha256").hexdigest() == WEIGHTS_SHA256
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16).eval()
    torch.backends.quantized.engine = "x86"
    # Quantize projections one at a time without upcasting the tied token matrices.
    for decoder in model.model.layers:
        for layer in (decoder.self_attn, decoder.mlp):
            for name, projection in list(layer.named_children()):
                if isinstance(projection, nn.Linear):
                    setattr(layer, name, IntegerProjection(projection))
    print("CPU model ready", sum(p.numel() for p in model.parameters()), flush=True)
    source = pd.read_csv(ROOT / "data/9/train.csv")
    chosen = source.loc[source.id.isin(pilot())]
    if words:
        arguments = (YES_NO_PROMPT, (("Да", "да"), ("Нет", "нет")), "")
        output = HERE / "ad_cpu_validation_words.csv"
    else:
        arguments = ()
        output = HERE / "ad_cpu_validation.csv"
    result = pd.Series(score(chosen, model, tokenizer, *arguments), index=chosen.id, name="raw")
    assert np.isfinite(result).all()
    result.to_csv(output)
    if not words:
        measure(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_directory", type=Path)
    parser.add_argument("--words", action="store_true", help="Score native Russian yes/no answer tokens.")
    options = parser.parse_args()
    main(options.model_directory, options.words)
