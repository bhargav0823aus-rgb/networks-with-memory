"""Three cells that read a sequence one step at a time and carry a memory forward.

    RNN    mixes the new input into its memory at every step, so old things fade
    GRU    has gates that decide how much of the memory to keep
    LSTM   keeps a separate memory that it only adds to or erases, plus gates for reading and writing

PyTorch supplies tensors and gradients. The cells themselves are written out here.
"""
import torch
from torch import nn

PARTS = {"RNN": 1, "GRU": 3, "LSTM": 4}


class Recurrent(nn.Module):
    def __init__(self, kind, n_in, size, rotate=True, remember=None):
        """remember: start the gates open enough to hold on to things for up to about this many steps."""
        super().__init__()
        self.kind, self.size, parts = kind, size, PARTS[kind]
        self.from_input = nn.Parameter(torch.empty(n_in, parts * size))
        self.from_memory = nn.Parameter(torch.empty(size, parts * size))
        self.bias = nn.Parameter(torch.zeros(parts * size))
        for p in range(parts):
            nn.init.xavier_uniform_(self.from_input.data[:, p * size:(p + 1) * size])
            block = torch.empty(size, size).uniform_(-(size ** -0.5), size ** -0.5)  # an ordinary random start
            if rotate:
                nn.init.orthogonal_(block)  # a rotation: at the start, it neither shrinks nor stretches the memory
            self.from_memory.data[:, p * size:(p + 1) * size] = block
        if kind == "LSTM":
            self.bias.data[size:2 * size] = 1.0  # start by keeping most of the memory at each step
        if remember and kind != "RNN":
            keep = torch.log(torch.empty(size).uniform_(1, remember))  # each memory unit gets its own time span
            self.bias.data[size:2 * size] = keep
            if kind == "LSTM":
                self.bias.data[:size] = -keep  # a unit that keeps for a long time should also write rarely

    def start(self, batch):
        zero = self.bias.new_zeros(batch, self.size)
        return (zero, zero) if self.kind == "LSTM" else zero

    def step(self, x, memory):
        """x: the input after it has been multiplied by from_input. Returns (output, new memory)."""
        if self.kind == "RNN":
            h = torch.tanh(x + memory @ self.from_memory)
            return h, h

        if self.kind == "GRU":
            old = memory @ self.from_memory
            x_reset, x_keep, x_new = x.chunk(3, 1)
            h_reset, h_keep, h_new = old.chunk(3, 1)
            reset, keep = torch.sigmoid(x_reset + h_reset), torch.sigmoid(x_keep + h_keep)
            new = torch.tanh(x_new + reset * h_new)
            h = keep * memory + (1 - keep) * new
            return h, h

        h, cell = memory
        write, keep, new, read = (x + h @ self.from_memory).chunk(4, 1)
        cell = torch.sigmoid(keep) * cell + torch.sigmoid(write) * torch.tanh(new)  # erase a little, add a little
        h = torch.sigmoid(read) * torch.tanh(cell)
        return h, (h, cell)

    def forward(self, x, memory=None):
        """x: (batch, steps, n_in). Returns every output, and the final memory."""
        memory = self.start(len(x)) if memory is None else memory
        out = []
        for one in (x @ self.from_input + self.bias).unbind(1):
            h, memory = self.step(one, memory)
            out.append(h)
        return torch.stack(out, 1), memory


def same_parameters(kind, n_in, target):
    """The memory size that gives each kind of cell about the same number of parameters."""
    size = 1
    while PARTS[kind] * (size + 1) * (n_in + size + 1 + 1) <= target:
        size += 1
    return size
