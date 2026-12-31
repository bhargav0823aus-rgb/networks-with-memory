# RNN, GRU and LSTM From Scratch

*The keys that I left on the table ___ missing.* To choose *are* and not *is*, you have to remember *keys* while you read six more words.

A **recurrent network** does this. It reads one step at a time and carries a memory along. This project builds the three classic kinds from scratch, **RNN**, **GRU** and **LSTM**, then tests how long each one can really remember.

![Two kinds of memory](images/cells.png)

## Where this is used

Between about 2014 and 2018, nearly everything that worked with language was built on these cells: translation services, speech recognition, and the suggestions on phone keyboards. Transformers have replaced them in most places, for two reasons. A recurrent network has to read one step after another, so it cannot make full use of a graphics card. And its memory has a fixed size, while a transformer can look back at every earlier word.

It is still worth knowing them. They need little memory of their own, so they run well on small devices and on endless streams such as sensor data. And the idea has come back: newer models for very long texts, such as Mamba, carry a memory along again. The problem they have to solve is the one on this page.

**A little history.** Jeffrey Elman's simple recurrent network dates from 1990. Sepp Hochreiter analysed the fading memory in his diploma thesis in 1991, and published the LSTM with Jürgen Schmidhuber in 1997. It took until about 2010 before computers were fast enough to show what it could do.

### The words used on this page

| Term | Meaning |
|---|---|
| Memory (hidden state) | the list of numbers that is passed from one step to the next |
| Gate | a number between 0 (closed) and 1 (open) that is multiplied with something, to let it through or not |
| Learning signal | the gradient that travels back from a mistake to the steps that caused it |
| Bits per letter | how many yes-or-no questions are needed on average to guess the next letter |

## Why memories fade

An RNN rewrites its whole memory at every step. If each step keeps 70% of what was there, very little is left after a while:

| Steps | Keeping 70% each time | Keeping 99% each time |
|---|---|---|
| 1 | 70% | 99% |
| 10 | 2.8% | 90% |
| 40 | 0.00006% | 67% |

This hurts twice. The memory fades, and so does the learning signal on its way back. A mistake at the end can no longer teach the network anything about the beginning. This is called the **vanishing gradient** problem.

The LSTM (1997) and the GRU (2014) add **gates**: small switches between 0 and 1 that decide how much to keep. A gate at 0.99 holds on to a memory for a long time.

**See it happen.** Take a memory of a single number. At each step it becomes `tanh(0.5 × input + 0.7 × memory)`. The first input is 1, and everything after that is 0:

| Step | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Memory | 0.46 | 0.31 | 0.22 | 0.15 | 0.10 | 0.07 |

Six steps later, hardly anything is left of the only thing that happened. A gate changes this completely, but only if it is *nearly fully* open:

![What is left of a memory with different gates](images/gates.png)

A gate at 0.9 sounds generous. After 40 steps, it has still lost almost everything.

## How the code works

All three cells are in [cells.py](src/memorynets/cells.py). PyTorch supplies the tensors and gradients. The cells are written out by hand, and a test checks that they match PyTorch's own.

**RNN.** Mix the new input with the old memory, and squash:

```python
h = torch.tanh(x + memory @ self.from_memory)
```

**GRU.** The `keep` gate decides how much of the old memory stays:

```python
new = torch.tanh(x_new + reset * h_new)
h = keep * memory + (1 - keep) * new
```

**LSTM.** A separate memory (`cell`) that is only erased or added to, a little at a time:

```python
cell = torch.sigmoid(keep) * cell + torch.sigmoid(write) * torch.tanh(new)
h = torch.sigmoid(read) * torch.tanh(cell)
```

One test forces the LSTM's gates to "keep everything, write nothing", runs 200 steps, and checks that the memory has not changed at all.

**How to read the GRU, line by line.** Say one unit of the memory holds 0.8, and the network sees an unimportant symbol.

1. The gate `keep` is calculated from the input and the old memory. Suppose it is 0.99.
2. `new` is a suggestion for a new value, say −0.5.
3. The result is 0.99 × 0.8 + 0.01 × (−0.5) = **0.787**. The memory has hardly moved.

When something important arrives, `keep` can drop to 0.1. The result is then 0.1 × 0.8 + 0.9 × (−0.5) = −0.37, and the unit holds something new. Each unit decides this for itself at every step.

The `reset` gate has a different job. It decides how much of the old memory is used when the suggestion is made. The LSTM separates these decisions further: one gate for erasing, one for writing, and one for showing the memory to the outside.

## Test 1: how long can it remember?

The network sees one important symbol out of eight, then a row of random ones that mean nothing. At the end it is asked: *what was the first symbol?* Guessing gives 12.5%.

![Memory test](results/memory.png)

| Cell | 20 steps | 40 steps | 80 steps | 160 steps |
|---|---|---|---|---|
| RNN, ordinary start | 100% | 36% | 12% | 13% |
| RNN, rotation start | 100% | 100% | 100% | 26% |
| GRU | 100% | 12% | 12% | 12% |
| LSTM | 100% | 75% | 41% | 13% |
| **GRU, open gates** | 100% | 100% | 100% | **100%** |
| **LSTM, open gates** | 100% | 100% | 100% | **100%** |

*Averages of three runs, each with about 12,000 numbers to learn and 1,000 training steps.*

**This surprised me.** Textbooks say that the LSTM fixed the RNN's memory. But with the usual settings, a plain RNN with a good start beat both the LSTM and the GRU.

**What matters most is how the gates start.** A GRU's `keep` gate normally starts at 0.5, so half of the memory disappears at every step. After 20 steps, one millionth is left. The gates *can* learn to stay open, but only if a learning signal gets through, and it has already faded. The left chart shows this before any training has happened.

So I started the gates open. Each memory unit gets its own time span, up to 200 steps:

```python
keep = torch.log(torch.empty(size).uniform_(1, remember))
```

Now both of them solve every length.

**Why this formula?** The gate goes through an S-curve, and the S-curve of log(*T*) is *T* / (*T* + 1). With *T* = 99, the gate starts at 0.99 and keeps 99% at each step. So *T* is roughly the number of steps that this unit will remember. The code draws a different *T* for each unit, between 1 and 200. Some units are quick and some are patient, and learning can use whichever it needs.

## Test 2: writing

Each network reads Wikipedia one letter at a time and guesses the next letter. All of them have about 1.1 million numbers to learn. The score is in **bits per letter**. One bit is a coin toss, so lower is better.

![Writing test](results/writing.png)

| Model | Bits per letter on new text |
|---|---|
| RNN | 2.35 |
| LSTM | 2.26 |
| LSTM, open gates | 2.27 |
| **GRU** | **2.06** |
| GRU, open gates | 2.26 |
| *xz, a zip program, as a yardstick* | *2.30* |

- **Gates help here.** The GRU and the LSTM both beat the plain RNN.
- **Open gates do not.** They solved the memory test perfectly. Here they made no real difference to the LSTM, and made the GRU clearly worse. My guess is that the last few letters matter most for the next one, so there is little to gain from holding on to something for 100 letters. The best start depends on the job.

The GRU's own writing, after about five minutes of training:

> The town of Herk was produced by the first to Catholic possess stated the work believed to at the south . He was the resave of the battalion soviet views of his record of horses .

It has learned to spell, and roughly what a sentence looks like. It means nothing at all.

### What a bit means

One bit is the answer to one yes-or-no question. The text has 100 different characters. Without any knowledge, it takes 6.6 such questions to find out which one comes next. The GRU needs 2.06. That is as if it had to choose between about 4 equally likely letters each time, and the plain RNN between about 5.

A zip program does something similar. It makes a file smaller by predicting what comes next. So a zip program can serve as a yardstick, and the better networks here predict English better than it does.

### How the training is organised

The text is cut into 256 long strips, which are read side by side, 100 letters at a time. The memory is carried from one piece to the next, so each strip feels like one continuous text. The learning signal, however, only travels back to the beginning of the current piece. Without that limit, the computer would have to remember every step since the start of the book.

Now and then, a learning signal does not fade but explodes. One such accident could ruin the network. So the total length of each step is limited (`clip_grad_norm_`).

## Where it goes wrong

**A training score that hid a problem.** In my first version, the training score improved steadily, while the score on held-back text jumped around: 7.0 bits at one check and 3.0 at the next. The likely reason: during training, the memory nearly always carried on from the text before. The network hardly ever started from an empty memory, and every check began with one. I now wipe a few memories (3%) at random during training, and since then the two scores have stayed close together.

**I looked for a memory unit with a clear job.** People have found units that switch on inside brackets or quotation marks. I searched for one in my LSTM. The best of its 468 units matched only weakly: 0.18 on new text, where 1 would be perfect. My network is small and was trained briefly, so this does not show that such units are rare.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 27 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                      # needs no data
python -m memorynets.recall LSTM      # test 1. Also: RNN, GRU, --open-gates, --ordinary-start
python download.py                    # 8 MB
python -m memorynets.train GRU        # test 2, about 5 minutes on a laptop GPU
python -m memorynets.fade
python -m memorynets.plots            # after running every version
```

## Questions you might ask

**Why give all three cells the same number of parameters, and not the same memory size?** A GRU unit needs three times as many numbers as an RNN unit, and an LSTM unit four times. With equal memory sizes, the LSTM would simply be the bigger model. Here the RNN has 968 memory units, the GRU 545 and the LSTM 468, and all have about 1.1 million numbers to learn.

**Why does a rotation help the plain RNN?** Multiplying by a table of random numbers usually shrinks the memory a little at each step. A rotation turns it and leaves its length alone. So at least at the beginning of the training, nothing gets lost.

**GRU or LSTM?** Here the GRU was better at writing, and both were perfect in the memory test once their gates started open. In published comparisons, there is no clear winner either. The GRU is simpler, so it is a good first choice.

**What would come next?** Longer training with several random starts, to see whether the order of the models stays the same.

## Limits

- The writing test uses one random seed and only 1,500 training steps. With more training, the order could change.
- In the memory test, "12%" means *not learned within 1,000 steps*, not *impossible*.

## Credits

- Hochreiter and Schmidhuber, *Long Short-Term Memory* (1997)
- Cho et al., *Learning Phrase Representations using RNN Encoder-Decoder* (2014), for the GRU
- Le, Jaitly and Hinton, *A Simple Way to Initialize Recurrent Networks of Rectified Linear Units* (2015), and Saxe et al. (2013), for careful starting points
- Tallec and Ollivier, *Can Recurrent Neural Networks Warp Time?* (2018), for starting the gates open
- Andrej Karpathy, *The Unreasonable Effectiveness of Recurrent Neural Networks* (2015), for the idea of looking inside
- WikiText-2, Merity et al. (2016), CC BY-SA 3.0
