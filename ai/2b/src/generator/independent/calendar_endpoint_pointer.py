"""Learn calendar endpoint selection from weakly supervised interval programs."""

import numpy as np
import torch
from torch import nn


class EndpointPointer(nn.Module):
    def __init__(self, pair_width):
        super().__init__()
        self.endpoint = nn.Sequential(nn.Linear(23, 24), nn.Tanh(), nn.Linear(24, 1))
        self.compatibility = nn.Linear(pair_width, 1)

    def forward(self, left, right, left_index, right_index, pair):
        a = self.endpoint(left).flatten()
        b = self.endpoint(right).flatten()
        preference = .5 * torch.tanh(self.compatibility(pair).flatten())
        return a, b, a[left_index] + b[right_index] + preference


def endpoint_inputs(packet):
    matrix = packet[0]
    assert matrix.shape[1] >= 63
    left = np.column_stack((matrix[:, :17], matrix[:, 49:55]))
    right = np.column_stack((matrix[:, 17:34], matrix[:, 55:61]))
    left, left_index = np.unique(left, axis=0, return_inverse=True)
    right, right_index = np.unique(right, axis=0, return_inverse=True)
    pair = np.column_stack((matrix[:, 34:49], matrix[:, 61:]))
    return tuple(torch.from_numpy(x) for x in (left, right, left_index, right_index, pair))


def fit_endpoint_pointer(pools, supervision, seed, endpoint_loss):
    examples = []
    for key, grades in supervision.items():
        # A match should be supported by at least one source before supervising a pointer.
        eligible = grades >= .35
        if not eligible.any():
            continue
        inputs = endpoint_inputs(pools[key])
        target = torch.from_numpy(eligible)
        quality = torch.from_numpy(grades[eligible])
        full = torch.from_numpy(grades >= 1)
        strong = full if full.any() else target
        examples.append((inputs, target, quality, strong, torch.from_numpy(pools[key][3])))
    if not examples:
        return None

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EndpointPointer(examples[0][0][-1].shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.12)
    for _ in range(16):
        order = rng.permutation(len(examples))
        for start in range(0, len(order), 10):
            batch = []
            for i in order[start:start + 10]:
                inputs, target, quality, strong, duplicates = examples[i]
                a, b, logits = model(*inputs)
                logits = logits - .5 * duplicates
                loss = torch.logsumexp(logits, dim=0) - torch.logsumexp(logits[target] + quality.log(), dim=0)
                if endpoint_loss:
                    left_ok = inputs[2][strong].unique()
                    right_ok = inputs[3][strong].unique()
                    partial_left = torch.logsumexp(a, dim=0) - torch.logsumexp(a[left_ok], dim=0)
                    partial_right = torch.logsumexp(b, dim=0) - torch.logsumexp(b[right_ok], dim=0)
                    loss = loss + .25 * (partial_left + partial_right)
                batch.append(loss)
            optimizer.zero_grad(set_to_none=True)
            torch.stack(batch).mean().backward()
            optimizer.step()
    return model.eval()


def point_to_endpoints(model, packet):
    if model is None or packet is None:
        return dict(answer="skip", evidence=[])
    _, values, refs, duplicates, fallback = packet
    with torch.inference_mode():
        _, _, logits = model(*endpoint_inputs(packet))
        winner = int((logits - .5 * torch.from_numpy(duplicates)).argmax())
    return dict(answer=str(values[winner]), evidence=list(dict.fromkeys([*refs[winner], *fallback]))[:5])
