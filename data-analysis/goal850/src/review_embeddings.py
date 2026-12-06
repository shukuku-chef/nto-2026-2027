"""Extract sentence evidence with an existing frozen encoder for organizer evaluation."""
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENCODER = Path("/home/ig/nto/reference/2b/e5-fp16")

PROMPTS = [
    ("вкус, качество и выбор еды и напитков", "блюда, меню, порции, ингредиенты и приготовление", "вкусная или некачественная кухня, кофе и десерты"),
    ("обслуживание и отношение персонала к гостям", "официанты, сотрудники и сервис", "персонал вежливый, внимательный или грубый"),
    ("цены и соотношение цены и качества", "дорого или дёшево, стоимость, скидка и счёт", "доступные или завышенные цены на блюда"),
    ("атмосфера, интерьер и местоположение заведения", "уют, музыка, шум, чистота и удобство зала", "внешний вид помещения, расположение и обстановка"),
    ("долгое ожидание или скорость обслуживания", "время приготовления, доставки, очереди и ожидания", "как долго готовили заказ или несли блюда"),
    ("общее впечатление и рекомендация без конкретных подробностей", "иная тема, не связанная с едой, услугами, ценой, местом или ожиданием", "субъективное впечатление без конкретного аспекта"),
]


def slices(text):
    cleaned = re.sub(r"\\n|\n+", " ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    chunks = [s for s in re.split(r"(?<=[.!?…])\s+", cleaned) if len(s.strip()) >= 12]
    if not chunks:
        chunks = [cleaned]
    # Keep local evidence from the whole review at bounded cost.
    if len(chunks) > 10:
        chunks = [chunks[j] for j in np.linspace(0, len(chunks) - 1, 10, dtype=int)]
    return cleaned, chunks


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
    model = AutoModel.from_pretrained(ENCODER, local_files_only=True, dtype=torch.float32).eval()
    books = [pd.read_csv(ROOT / "data/10" / f"{split}.csv") for split in ("train", "test")]
    reviews = pd.concat(books, ignore_index=True)
    parts = reviews.text.fillna("").map(slices)
    variants = [parts.map(lambda pair: "passage: " + pair[0]).tolist(),
                ["query: " + p for group in PROMPTS for p in group]]
    sentences = parts.map(lambda pair: pair[1]).tolist()
    unique_sentences = list(dict.fromkeys("passage: " + s for row in sentences for s in row))
    lookup = {s: i for i, s in enumerate(unique_sentences)}
    variants.append(unique_sentences)

    @torch.inference_mode()
    def encode(texts):
        order = sorted(range(len(texts)), key=lambda j: len(texts[j]))
        features = np.empty((len(order), model.config.hidden_size), dtype=np.float32)
        for i in range(0, len(order), 48):
            batch = order[i:i+48]
            inputs = tokenizer([texts[j] for j in batch], padding=True, truncation=True,
                               max_length=256, return_tensors="pt")
            output = model(**inputs).last_hidden_state
            mask = inputs.attention_mask[:, :, None].float()
            x = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            features[batch] = torch.nn.functional.normalize(x).numpy()
            if i % 2400 == 0:
                print("encoded", i + len(batch), "of", len(texts), flush=True)
        return features

    whole, seed, sentence = [encode(v) for v in variants]
    seed_group = seed.reshape(6, -1, seed.shape[-1])
    index = [[lookup["passage: " + s] for s in row] for row in sentences]
    avg = np.stack([sentence[ix].mean(axis=0) for ix in index])
    head = sentence[[ix[0] for ix in index]]
    last = sentence[[ix[-1] for ix in index]]
    similarities = (sentence @ seed.T).reshape(len(sentence), 6, -1).max(axis=-1)
    maximum = np.stack([similarities[ix].max(axis=0) for ix in index])
    contrast = similarities - similarities.mean(axis=1, keepdims=True)
    relative = np.stack([contrast[ix].max(axis=0) for ix in index])
    np.savez_compressed(HERE / "review_embeddings.npz", ids=reviews.id.to_numpy(), whole=whole,
                        mean=avg, first=head, last=last, max_score=maximum, relative_score=relative,
                        whole_score=(whole @ seed_group.reshape(len(seed), -1).T).reshape(len(whole), 6, -1).max(axis=2))


if __name__ == "__main__":
    main()
