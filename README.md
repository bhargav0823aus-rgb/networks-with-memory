# Networks With Memory

<!-- series -->
*Project 14 of 20 in my NLP from scratch series. Previous: [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd) · next: [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters)*
<!-- /series -->

*The keys that I left on the table ___ missing.* To choose *are* and not *is*, you have to remember *keys* while you read six more words.

A **recurrent network** does this. It reads one step at a time and carries a memory along. This project builds the three classic kinds from scratch, **RNN**, **GRU** and **LSTM**, then tests how long each one can really remember.

![Two kinds of memory](images/cells.png)

## Why memories fade

An RNN rewrites its whole memory at every step. If each step keeps 70% of what was there, very little is left after a while:

| Steps | Keeping 70% each time | Keeping 99% each time |
|---|---|---|
| 1 | 70% | 99% |
| 10 | 2.8% | 90% |
| 40 | 0.00006% | 67% |

This hurts twice. The memory fades, and so does the learning signal on its way back. A mistake at the end can no longer teach the network anything about the beginning. This is called the **vanishing gradient** problem.

The LSTM (1997) and the GRU (2014) add **gates**: small switches between 0 and 1 that decide how much to keep. A gate at 0.99 holds on to a memory for a long time.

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

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. **Networks With Memory**: RNN, GRU, LSTM (you are here)
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
