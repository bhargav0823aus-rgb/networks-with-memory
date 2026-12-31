import pytest
import torch

from memorynets.cells import PARTS, Recurrent, same_parameters
from memorynets.writer import Writer, write


@pytest.mark.parametrize("kind", ["RNN", "GRU", "LSTM"])
def test_matches_pytorch(kind):
    torch.manual_seed(0)
    mine, n = Recurrent(kind, 5, 7), PARTS[kind]
    other = getattr(torch.nn, kind)(5, 7, batch_first=True)
    order = [0, 1, 2, 3] if kind == "LSTM" else list(range(n))
    with torch.no_grad():
        pieces = lambda t: torch.cat([t[..., 7 * k:7 * (k + 1)] for k in order], -1)
        other.weight_ih_l0.copy_(pieces(mine.from_input).T)
        other.weight_hh_l0.copy_(pieces(mine.from_memory).T)
        other.bias_ih_l0.copy_(pieces(mine.bias))
        other.bias_hh_l0.zero_()
    x = torch.randn(3, 11, 5)
    assert torch.allclose(mine(x)[0], other(x)[0], atol=1e-6)


@pytest.mark.parametrize("kind", ["RNN", "GRU", "LSTM"])
def test_reading_in_two_parts_gives_the_same_answer(kind):
    cell, x = Recurrent(kind, 4, 6), torch.randn(2, 10, 4)
    first, memory = cell(x[:, :4])
    second, _ = cell(x[:, 4:], memory)
    assert torch.allclose(torch.cat((first, second), 1), cell(x)[0], atol=1e-6)


def test_open_and_closed_gates():
    """Force the LSTM to keep everything and write nothing. Its memory must not change at all."""
    cell = Recurrent("LSTM", 3, 5)
    with torch.no_grad():
        cell.from_input.zero_(), cell.from_memory.zero_()
        cell.bias[:5], cell.bias[5:10] = -100.0, 100.0
    memory = (torch.randn(1, 5), torch.randn(1, 5))
    _, (_, after) = cell(torch.randn(1, 200, 3), memory)
    assert torch.allclose(after, memory[1])


def test_open_gates_hold_a_memory_for_longer():
    def left_after(remember, steps=100):
        torch.manual_seed(0)
        cell = Recurrent("LSTM", 3, 50, remember=remember)
        x = torch.randn(1, steps, 3)
        a, b = (cell(x, (torch.zeros(1, 50), torch.full((1, 50), v)))[1][1] for v in (0.0, 1.0))
        return (a - b).abs().mean().item()
    assert left_after(200) > 100 * left_after(None)


def test_sizes_are_fair():
    counts = [sum(p.numel() for p in Recurrent(k, 64, same_parameters(k, 64, 200_000)).parameters()) for k in PARTS]
    assert max(counts) <= 200_000 and min(counts) > 195_000


def test_writer_can_memorise():
    torch.manual_seed(0)
    ids = torch.tensor([[1, 2, 3, 1, 4, 3, 2, 2, 4, 1]])  # after a 1 comes 2 or 4, so it has to remember more than one letter
    model = Writer("GRU", 5, 32, 8)
    step = torch.optim.Adam(model.parameters(), 0.01)
    for _ in range(200):
        loss = torch.nn.functional.cross_entropy(model(ids[:, :-1])[0].flatten(0, 1), ids[:, 1:].flatten())
        step.zero_grad()
        loss.backward()
        step.step()
    assert loss < 0.05 and len(write(model, list("?abcd"), "a", 5)) == 6
