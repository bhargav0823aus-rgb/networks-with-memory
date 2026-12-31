"""Teach each cell to write, with the same number of parameters and the same amount of text."""
import argparse
import json
import lzma
import math
import time
from pathlib import Path

import torch

from .cells import same_parameters
from .writer import Writer, load, write


def batches(ids, size, steps):
    """Cut the text into `size` long strips and read them side by side, so the memory can carry on from one batch to the next."""
    n = (len(ids) - 1) // size
    x, y = ids[: n * size].view(size, n), ids[1: n * size + 1].view(size, n)
    while True:
        for i in range(0, n - steps + 1, steps):
            yield x[:, i:i + steps], y[:, i:i + steps], i == 0


@torch.no_grad()
def bits(model, ids, device, size=64, steps=250, most=None):
    """Average bits needed per character. Lower means better guesses. 1 bit is a coin toss."""
    model.eval()
    memory, total, count = None, 0.0, 0
    n = (len(ids) - 1) // size // steps
    for (x, y, new), _ in zip(batches(ids.to(device), size, steps), range(min(n, most or n))):
        scores, memory = model(x, None if new else memory)
        total += torch.nn.functional.cross_entropy(scores.flatten(0, 1), y.flatten(), reduction="sum").item()
        count += y.numel()
    model.train()
    return total / count / math.log(2)


def sometimes_forget(memory, chance=0.03):
    """Wipe a few memories at random. Otherwise the model never practises starting from nothing, and a test begins that way."""
    parts = memory if isinstance(memory, tuple) else (memory,)
    keep = (torch.rand(len(parts[0]), 1, device=parts[0].device) > chance).float()
    parts = tuple(p.detach() * keep for p in parts)
    return parts if isinstance(memory, tuple) else parts[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["RNN", "GRU", "LSTM"])
    p.add_argument("--open-gates", action="store_true", help="start with gates that keep the memory for up to 100 letters")
    p.add_argument("--rounds", type=int, default=1500)
    p.add_argument("--parameters", type=int, default=1_000_000)
    a = p.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    text, letters, ids = load()
    model = Writer(a.kind, len(letters), same_parameters(a.kind, 64, a.parameters), remember=100 if a.open_gates else None).to(device)
    step, start, memory, history = torch.optim.Adam(model.parameters(), 2e-3), time.time(), None, []
    plan = torch.optim.lr_scheduler.OneCycleLR(step, 4e-3, total_steps=a.rounds, pct_start=0.05)
    for r, (x, y, new) in zip(range(1, a.rounds + 1), batches(ids["train"].to(device), 256, 100)):
        scores, memory = model(x, None if new or memory is None else sometimes_forget(memory))
        loss = torch.nn.functional.cross_entropy(scores.flatten(0, 1), y.flatten())
        step.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stops one bad batch from throwing everything off
        step.step()
        plan.step()
        if r % (a.rounds // 10) == 0:
            history.append([r, round(loss.item() / math.log(2), 3), round(bits(model, ids["validation"], device, most=20), 3)])
            print(a.kind, history[-1], f"{time.time() - start:.0f}s", flush=True)
    Path("artifacts").mkdir(exist_ok=True), Path("results").mkdir(exist_ok=True)
    torch.save({"kind": a.kind, "size": model.cell.size, "letters": letters, "state": model.state_dict()}, f"artifacts/{a.kind}{'_open' if a.open_gates else ''}.pt")
    raw = text["test"].encode()
    report = {"kind": a.kind, "memory_size": model.cell.size, "parameters": sum(q.numel() for q in model.parameters()), "seconds": round(time.time() - start),
              "history": history, "test_bits_per_character": round(bits(model, ids["test"], device), 4), "letters": len(letters),
              "xz_bits_per_character": round(len(lzma.compress(raw, preset=9)) * 8 / len(text["test"]), 3),
              "sample": write(model, letters, " The town of ", 300)}
    Path(f"results/{a.kind.lower()}{'_open' if a.open_gates else ''}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print({k: v for k, v in report.items() if k != "sample"}, "\n", report["sample"].encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
