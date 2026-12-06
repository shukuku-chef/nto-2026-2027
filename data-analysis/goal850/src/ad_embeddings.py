"""Generate local semantic features from official Telegram text for an organizer experiment."""
from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from review_embeddings import ENCODER

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def input_text(s):
    s = re.sub(r"\s+", " ", s)
    if len(s) > 1250:
        s = s[:740] + " … " + s[-510:]
    return "passage: " + s


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
    model = AutoModel.from_pretrained(ENCODER, local_files_only=True, dtype=torch.float32).eval()
    sets = [pd.read_csv(ROOT / "data/9" / f"{split}.csv") for split in ("train", "test")]
    joined = pd.concat(sets, ignore_index=True)
    text = joined.text.fillna("").map(input_text).tolist()
    order = sorted(range(len(text)), key=lambda i: len(text[i]))
    vectors = np.empty((len(order), model.config.hidden_size), dtype=np.float32)
    for i in range(0, len(order), 48):
        indexes = order[i:i+48]
        inputs = tokenizer([text[j] for j in indexes], padding=True, truncation=True, max_length=256,
                           return_tensors="pt")
        h = model(**inputs).last_hidden_state
        mask = inputs.attention_mask[:, :, None].float()
        vectors[indexes] = torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1)).numpy()
        if i % 1920 == 0:
            print("encoded", i + len(indexes), "of", len(text), flush=True)
    np.savez_compressed(HERE / "ad_embeddings.npz", ids=joined.id.to_numpy(), vectors=vectors)


if __name__ == "__main__":
    main()
