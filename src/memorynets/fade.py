"""How far back can each cell feel? And can we find a memory unit that does something we understand?"""
import json
from pathlib import Path

import torch

from .cells import Recurrent
from .writer import Writer, load

STARTS = {"RNN, ordinary start": ("RNN", False, None), "RNN, rotation start": ("RNN", True, None), "GRU": ("GRU", True, None), "GRU, open gates": ("GRU", True, 200),
          "LSTM": ("LSTM", True, None), "LSTM, open gates": ("LSTM", True, 200)}


def feel(cell, x):
    """The gradient of the final output with respect to the memory at every earlier step, compared with the last step."""
    memory, saved = cell.start(len(x)), []
    for one in (x @ cell.from_input + cell.bias).unbind(1):
        memory = tuple(m.detach().requires_grad_() if not saved else m for m in memory) if isinstance(memory, tuple) else memory
        h, memory = cell.step(one, memory)
        parts = memory if isinstance(memory, tuple) else (memory,)
        for p in parts:
            p.retain_grad()
        saved.append(parts)
    (h * torch.randn_like(h)).sum().backward()
    size = [sum(p.grad.pow(2).sum(1) for p in parts if p.grad is not None).sqrt().mean().item() for parts in saved]
    return [s / size[-1] for s in reversed(size)]


def spans(steps=100, tries=10, size=64):
    out = {}
    for name, (kind, rotate, remember) in STARTS.items():
        total = torch.zeros(steps)
        for seed in range(tries):
            torch.manual_seed(seed)
            total += torch.tensor(feel(Recurrent(kind, 16, size, rotate, remember), torch.randn(8, steps, 16)))
        out[name] = [float(f"{v:.3g}") for v in total / tries]
    return out


@torch.no_grad()
def bracket_unit(n=40_000):
    """Look for a unit that is on inside brackets. Choose it on one half of the text and check it on the other."""
    saved = torch.load("artifacts/LSTM.pt", map_location="cpu")
    model = Writer("LSTM", len(saved["letters"]), saved["size"])
    model.load_state_dict(saved["state"])
    text, _, ids = load()
    text, x = text["test"][:n], model.vectors[ids["test"][:n]][None] @ model.cell.from_input + model.cell.bias
    memory, cells = model.cell.start(1), []
    for one in x.unbind(1):
        _, memory = model.cell.step(one, memory)
        cells.append(memory[1][0])
    cells = torch.stack(cells).tanh()
    inside, depth = torch.zeros(n), 0
    for i, c in enumerate(text):
        depth = min(depth + 1, 1) if c == "(" else 0 if c in ")\n" else depth
        inside[i] = depth
    half = n // 2

    def match(a, b):
        a, b = a - a.mean(0), b - b.mean()
        return (a * b[:, None]).sum(0) / (a.norm(dim=0) * b.norm() + 1e-9)

    found = match(cells[:half], inside[:half])
    unit = int(found.abs().argmax())
    sign = 1 if found[unit] > 0 else -1
    check = float(match(cells[half:, unit:unit + 1], inside[half:])[0]) * sign
    typical = float(match(cells[half:], inside[half:]).abs().median())
    begin = next(i for i in range(half, n) if text[i] == "(" and 25 < text[i:].find(")") < 60 and "\n" not in text[i - 60:i + 130]) - 55
    return {"unit": unit, "of": cells.shape[1], "match_when_chosen": round(float(found[unit].abs()), 3), "match_on_new_text": round(check, 3),
            "typical_unit": round(typical, 3), "text": text[begin:begin + 180], "values": [round(float(v) * sign, 3) for v in cells[begin:begin + 180, unit]]}


def main():
    report = {"feel": spans()}
    if Path("artifacts/LSTM.pt").exists():
        report["bracket_unit"] = bracket_unit()
        print({k: v for k, v in report["bracket_unit"].items() if k not in ("values", "text")})
    Path("results/fade.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: [v[i] for i in (0, 10, 40, 99)] for k, v in report["feel"].items()})


if __name__ == "__main__":
    main()
