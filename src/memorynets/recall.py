"""A pure memory test. The first symbol matters, then come N random symbols that do not. At the end: what was the first one?"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from .cells import Recurrent, same_parameters

SYMBOLS, NOISE = 8, 8


def make(n, wait, rng):
    first = torch.randint(SYMBOLS, (n, 1), generator=rng)
    return torch.cat((first, SYMBOLS + torch.randint(NOISE, (n, wait), generator=rng), torch.full((n, 1), SYMBOLS + NOISE)), 1), first[:, 0]


class Rememberer(nn.Module):
    def __init__(self, kind, size, rotate=True, remember=None):
        super().__init__()
        self.cell = Recurrent(kind, SYMBOLS + NOISE + 1, size, rotate, remember)
        self.out = nn.Parameter(torch.randn(size, SYMBOLS) * 0.1)

    def forward(self, ids):
        return self.cell(torch.nn.functional.one_hot(ids, SYMBOLS + NOISE + 1).float())[0][:, -1] @ self.out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["RNN", "GRU", "LSTM"])
    p.add_argument("--ordinary-start", action="store_true", help="start from ordinary random numbers, not from a rotation")
    p.add_argument("--open-gates", action="store_true", help="start with gates that keep the memory for a long time")
    p.add_argument("--rounds", type=int, default=1000)
    a = p.parse_args()
    torch.set_num_threads(4)
    table, start = {}, time.time()
    for wait in (5, 10, 20, 40, 80, 160):
        scores = []
        for seed in range(3):
            torch.manual_seed(seed)
            rng = torch.Generator().manual_seed(seed + 100)
            model = Rememberer(a.kind, same_parameters(a.kind, SYMBOLS + NOISE + 1, 12_000), not a.ordinary_start,
                               200 if a.open_gates else None)
            step = torch.optim.Adam(model.parameters(), 3e-3)
            for _ in range(a.rounds):
                x, y = make(64, wait, rng)
                loss = torch.nn.functional.cross_entropy(model(x), y)
                step.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                step.step()
                if loss < 0.002:  # solved, no need to go on
                    break
            with torch.no_grad():
                x, y = make(2000, wait, torch.Generator().manual_seed(999))
                scores.append(round((model(x).argmax(1) == y).float().mean().item(), 4))
        table[wait] = scores
        print(a.kind, wait, scores, f"{time.time() - start:.0f}s", flush=True)
        Path("results").mkdir(exist_ok=True)
        Path(f"results/recall_{a.kind.lower()}{'_ordinary' if a.ordinary_start else '_open' if a.open_gates else ''}.json").write_text(json.dumps({"rounds": a.rounds, "guessing": 1 / SYMBOLS, "accuracy": table}, indent=2))


if __name__ == "__main__":
    main()
