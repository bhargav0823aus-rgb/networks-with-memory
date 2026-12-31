# Code map: Networks With Memory

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)

Each box is a file. Orange boxes are the ones you run. An arrow from A to B means that A uses something from B.

## Files

| File | What it is for | Uses |
|---|---|---|
| [cells.py](../src/memorynets/cells.py) | The three memory cells: RNN, GRU and LSTM. | nothing else here |
| [writer.py](../src/memorynets/writer.py) | A model that writes one letter at a time. | [cells.py](#cellspy) |
| [recall.py](../src/memorynets/recall.py) | A pure memory test: what was the first symbol? | [cells.py](#cellspy) |
| [fade.py](../src/memorynets/fade.py) | Measures how fast each memory fades. | [cells.py](#cellspy), [writer.py](#writerpy) |
| [train.py](../src/memorynets/train.py) | Trains the writers. | [cells.py](#cellspy), [writer.py](#writerpy) |
| [plots.py](../src/memorynets/plots.py) | Draws the charts. | nothing else here |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## cells.py

The three memory cells: RNN, GRU and LSTM.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Recurrent`](../src/memorynets/cells.py#L15) | One class for all three kinds of cell | They share everything except one step | `Rememberer.__init__` in recall.py, `Writer.__init__` in writer.py, `spans` in fade.py |
| [`.__init__()`](../src/memorynets/cells.py#L16) | Creates the tables and decides how the memory starts | The start turns out to matter more than the kind of cell | runs when you create one |
| [`.start()`](../src/memorynets/cells.py#L37) | Makes a memory filled with zeros | Every new text has to begin with an empty memory | `.forward()` |
| [`.step()`](../src/memorynets/cells.py#L41) | Takes in one input and updates the memory | The heart of the project: each cell has its own few lines | `.forward()` |
| [`.forward()`](../src/memorynets/cells.py#L62) | Reads a whole sequence, step by step | Returns every output and the final memory | runs when you call the object, as in `x(...)` |
| [`same_parameters()`](../src/memorynets/cells.py#L72) | Finds the memory size that gives each cell the same number of parameters | Makes the comparison fair | `main` in recall.py, `main` in train.py |

## writer.py

A model that writes one letter at a time.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Writer`](../src/memorynets/writer.py#L15) | Letter vectors, a memory cell and an output table | The same around every kind of cell | `bracket_unit` in fade.py, `main` in train.py |
| [`.__init__()`](../src/memorynets/writer.py#L16) | Creates the letter vectors, the memory cell and the output table | You choose the kind of cell. Everything around it stays the same | runs when you create one |
| [`.forward()`](../src/memorynets/writer.py#L22) | Scores every possible next letter | Used for training and for writing | runs when you call the object, as in `x(...)` |
| [`load()`](../src/memorynets/writer.py#L27) | Reads Wikipedia text as numbers | Rare letters share one number | `bracket_unit` in fade.py, `main` in train.py |
| [`write()`](../src/memorynets/writer.py#L39) | Writes new text, letter by letter | Lets you see what the model has learned | `main` in train.py |

## recall.py

A pure memory test: what was the first symbol?

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`make()`](../src/memorynets/recall.py#L15) | Makes sequences whose first symbol must be remembered | The symbols in between are only noise | `main` |
| [`class Rememberer`](../src/memorynets/recall.py#L20) | A small model for this test | A memory cell with an output table | `main` |
| [`.__init__()`](../src/memorynets/recall.py#L21) | Creates the cell and the output | You choose the kind and its starting point | runs when you create one |
| [`.forward()`](../src/memorynets/recall.py#L26) | Reads the sequence and answers at the end | It has to have kept the first symbol | runs when you call the object, as in `x(...)` |
| [`main()`](../src/memorynets/recall.py#L30) | Trains with longer and longer waits | Shows where each cell gives up | you, from the command line |

## fade.py

Measures how fast each memory fades.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`feel()`](../src/memorynets/fade.py#L14) | Measures how much an early step still affects the end | If this is zero, the model cannot learn from that step | `spans` |
| [`spans()`](../src/memorynets/fade.py#L29) | Repeats this for every cell, before any training | Explains the results of the recall test | `main` |
| [`bracket_unit()`](../src/memorynets/fade.py#L41) | Looks for a memory unit that is on inside brackets | A search that found no clear example, and says so | `main` |
| [`main()`](../src/memorynets/fade.py#L73) | Runs both and saves the results | Produces the first chart in the README | you, from the command line |

## train.py

Trains the writers.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`batches()`](../src/memorynets/train.py#L15) | Cuts the text into long strips, read side by side | The memory can carry on from one batch to the next | `bits`, `main` |
| [`bits()`](../src/memorynets/train.py#L25) | Measures how many bits the model needs per letter | Lower means better guesses, and it can be compared with a zip program | `main` |
| [`sometimes_forget()`](../src/memorynets/train.py#L38) | Wipes a few memories at random | The model must also practise starting from nothing | `main` |
| [`main()`](../src/memorynets/train.py#L46) | Trains one writer, tests it, and lets it write | You choose the cell on the command line | you, from the command line |

## plots.py

Draws the charts.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`read()`](../src/memorynets/plots.py#L17) | Loads one results file by its name | The charts combine a dozen of these files | `main` |
| [`main()`](../src/memorynets/plots.py#L21) | Draws the memory chart and the writing chart | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L14) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_memorynets.py](../tests/test_memorynets.py)**

- Matches pytorch
- Reading in two parts gives the same answer
- Open and closed gates
- Open gates hold a memory for longer
- Sizes are fair
- Writer can memorise
