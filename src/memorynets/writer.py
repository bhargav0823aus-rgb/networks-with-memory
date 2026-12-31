"""A model that reads text one character at a time and guesses the next one."""
import os
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from .cells import Recurrent

DATA = Path(os.environ.get("DATA_DIR", "data"))


class Writer(nn.Module):
    def __init__(self, kind, letters, size, n_in=64, remember=None):
        super().__init__()
        self.vectors = nn.Parameter(torch.randn(letters, n_in) * 0.1)
        self.cell = Recurrent(kind, n_in, size, remember=remember)
        self.out, self.bias = nn.Parameter(torch.randn(size, letters) * 0.02), nn.Parameter(torch.zeros(letters))

    def forward(self, ids, memory=None):
        h, memory = self.cell(self.vectors[ids], memory)
        return h @ self.out + self.bias, memory


def load():
    """Text as numbers. Rare characters become one shared "unknown" character."""
    text = {}
    for split in ("train", "validation", "test"):
        rows = pd.read_parquet(DATA / f"wikitext_{split}.parquet")["text"]
        text[split] = "".join(rows).replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    letters = ["\ufffd"] + sorted(c for c, n in Counter(text["train"]).items() if n >= 100)
    index = {c: i for i, c in enumerate(letters)}
    return text, letters, {k: torch.tensor([index.get(c, 0) for c in t]) for k, t in text.items()}


@torch.no_grad()
def write(model, letters, start, n, heat=0.7, seed=0):
    device, index = model.bias.device, {c: i for i, c in enumerate(letters)}
    rng = torch.Generator(device).manual_seed(seed)
    ids, memory, out = torch.tensor([[index.get(c, 0) for c in start]], device=device), None, start
    for _ in range(n):
        scores, memory = model(ids, memory)
        scores[0, -1, 0] = -1e9  # never write the "unknown" character
        ids = torch.multinomial((scores[:, -1] / heat).softmax(-1), 1, generator=rng)
        out += letters[ids.item()]
    return out
