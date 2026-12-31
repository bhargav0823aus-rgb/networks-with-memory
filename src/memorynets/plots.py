"""Draw the four experiments: fading, recall, writing, and one memory unit at work."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, PURPLE, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#7b4aa3", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})
LOOKS = {"RNN, ordinary start": (GREY, "-"), "RNN, rotation start": (ORANGE, "-"), "GRU": (GREEN, "-"), "GRU, open gates": (GREEN, "--"),
         "LSTM": (BLUE, "-"), "LSTM, open gates": (BLUE, "--")}
FILES = {"RNN, ordinary start": "rnn_ordinary", "RNN, rotation start": "rnn", "GRU": "gru", "GRU, open gates": "gru_open", "LSTM": "lstm", "LSTM, open gates": "lstm_open"}


def read(name):
    return json.loads(Path(f"results/{name}.json").read_text(encoding="utf-8"))


def main():
    fade = read("fade")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for name, values in fade["feel"].items():
        colour, line = LOOKS[name]
        a.plot(range(len(values)), [max(v, 1e-12) for v in values], color=colour, ls=line, lw=2, label=name)
    a.set_yscale("log")
    a.set(xlabel="Steps back in time", ylabel="How much the model still feels it", title="Before any training: how far back can it feel?", ylim=(1e-10, 5))
    for name, file in FILES.items():
        table = read(f"recall_{file}")["accuracy"]
        colour, line = LOOKS[name]
        b.plot(range(len(table)), [100 * sum(v) / len(v) for v in table.values()], marker="o", color=colour, ls=line, lw=2, label=name)
    b.axhline(12.5, color="#444", lw=1, ls=":")
    b.text(0, 15, "guessing", color="#444", fontsize=8.5)
    b.set_xticks(range(len(table)), list(table))
    b.set(xlabel="Steps between seeing the symbol and being asked", ylabel="Right answers (%)", title="After training: can it remember the first symbol?", ylim=(0, 112))
    b.text(5, 104, "GRU and LSTM with open gates (the lines overlap)", ha="right", fontsize=8.5, color=BLUE)
    fig.legend(*a.get_legend_handles_labels(), frameon=False, ncol=6, loc="lower center", fontsize=9, handlelength=2.6)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("results/memory.png")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.7), width_ratios=[1.15, 1])
    runs = {"RNN": ("rnn", ORANGE, "-"), "GRU": ("gru", GREEN, "-"), "GRU, open gates": ("gru_open", GREEN, "--"), "LSTM": ("lstm", BLUE, "-"), "LSTM, open gates": ("lstm_open", BLUE, "--")}
    rows = [("xz, a zip program", read("lstm")["xz_bits_per_character"], "#d5d5d5")]
    for name, (file, colour, line) in runs.items():
        r = read(file)
        a.plot([h[0] for h in r["history"]], [h[2] for h in r["history"]], marker="o", ms=4, color=colour, ls=line, label=name)
        rows.append((name, r["test_bits_per_character"], colour))
    a.set(xlabel="Training step", ylabel="Bits per letter on held-back text", title="Learning to predict the next letter")
    a.legend(frameon=False)
    bars = b.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=[r[2] for r in rows][::-1], height=0.6)
    b.bar_label(bars, fmt="%.2f", padding=4)
    b.set(xlabel="Bits per letter on new text (lower is better)", xlim=(0, 2.8))
    fig.tight_layout()
    fig.savefig("results/writing.png")


if __name__ == "__main__":
    main()
