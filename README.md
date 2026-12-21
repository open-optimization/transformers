# Building language models from scratch

Open Optimization · Worked examples, mathematical notes, experiments and code. Start with a railway announcement and finish with a working 6,819,072-parameter causal decoder.

## Unit 1 · Text and tokenization

**1.1 · What does a language model learn?** — [Notes](course/11/Notes.md) · [Notebook](course/11/Lab.ipynb) · [Interactive lab](course/11/Explorer.html) · [Captions](course/11/Captions.srt)

**1.2 · From raw text to an assistant** — [Notes](course/12/Notes.md) · [Notebook](course/12/Lab.ipynb) · [Interactive lab](course/12/Explorer.html) · [Captions](course/12/Captions.srt)

**1.3 · How computers read text** — [Notes](course/13/Notes.md) · [Notebook](course/13/Lab.ipynb) · [Interactive lab](course/13/Explorer.html) · [Captions](course/13/Captions.srt)

**1.4 · Train a tokenizer by hand** — [Notes](course/14/Notes.md) · [Notebook](course/14/Lab.ipynb) · [Interactive lab](course/14/Explorer.html) · [Captions](course/14/Captions.srt)

## Unit 2 · PyTorch and resource accounting

**2.1 · Tensors without the guesswork** — [Notes](course/21/Notes.md) · [Notebook](course/21/Lab.ipynb) · [Interactive lab](course/21/Explorer.html) · [Captions](course/21/Captions.srt)

**2.2 · Will the model fit?** — [Notes](course/22/Notes.md) · [Notebook](course/22/Lab.ipynb) · [Interactive lab](course/22/Explorer.html) · [Captions](course/22/Captions.srt)

**2.3 · What backward actually computes** — [Notes](course/23/Notes.md) · [Notebook](course/23/Lab.ipynb) · [Interactive lab](course/23/Explorer.html) · [Captions](course/23/Captions.srt)

**2.4 · Train, save and restart a model** — [Notes](course/24/Notes.md) · [Notebook](course/24/Lab.ipynb) · [Interactive lab](course/24/Explorer.html) · [Captions](course/24/Captions.srt)

## Unit 3 · Transformer architecture

**3.1 · How attention works** — [Notes](01/Notes.pdf) · [Notebook](01/Lab.ipynb) · [Interactive lab](01/Explorer.html) · [Scene guide](01/Scene-Guide.pdf)

**3.2 · Multiple heads and the cost of context** — [Notes](course/32/Notes.md) · [Notebook](course/32/Lab.ipynb) · [Interactive lab](course/32/Explorer.html) · [Captions](course/32/Captions.srt)

**3.3 · How word order enters attention** — [Notes](course/33/Notes.md) · [Notebook](course/33/Lab.ipynb) · [Interactive lab](course/33/Explorer.html) · [Captions](course/33/Captions.srt)

**3.4 · Inside a modern transformer block** — [Notes](course/34/Notes.md) · [Notebook](course/34/Lab.ipynb) · [Interactive lab](course/34/Explorer.html) · [Captions](course/34/Captions.srt)

**3.5 · Design a transformer on a budget** — [Notes](course/35/Notes.md) · [Notebook](course/35/Lab.ipynb) · [Interactive lab](course/35/Explorer.html) · [Captions](course/35/Captions.srt)

## Use the materials

Download an Explorer.html with **Download raw file** and open it locally. Each contains a light/dark theme, a parameter experiment and a scene picker. Run the notebook cells in order, or install the [dependencies](course/requirements.txt) in a Python 3.12 virtual environment with `python -m pip install -r course/requirements.txt` and run e.g. `python course/24/Lab.py`. The labs run on CPU. Scene numbers are local to a lesson. [Course coverage and further reading](course/Coverage.md).

## Earlier short versions

The original compact lessons remain available below. Unit 3.1 uses the original attention video. The longer 3.2–3.4 lessons add material after Scene 07.

## 01 · How Attention Works

“The seal swam.” “The seal broke.” Same first two words, completely different pictures. When can a language model tell which seal you mean?

We’ll work through attention by hand, then build it in NumPy. You’ll see how queries and keys turn into weights, what values contribute, why we divide by the square root of the head width, and how to test whether a model can accidentally peek at the next word.

[Lecture notes and solved exercises](01/Notes.pdf) · [Illustrated scene guide](01/Scene-Guide.pdf) · [Jupyter notebook](01/Lab.ipynb) · [Python code](01/Lab.py) · [Interactive example](01/Explorer.html) · [Chapters](01/Chapters.txt) · [Captions](01/Captions.srt)

## 02 · Why Use Multiple Heads?

Can one wide attention head do the work of two smaller ones? Follow “the seal swam upstream” through two different sets of attention weights. We’ll build the projections by hand and see exactly what the example proves.

[Lecture notes and solved exercises](02/Notes.pdf) · [Jupyter notebook](02/Lab.ipynb) · [Python code](02/Lab.py) · [Interactive example](02/Explorer.html) · [Chapters](02/Chapters.txt) · [Captions](02/Captions.srt)

## 03 · How Words Get Their Positions

Dogs chase cats. Cats chase dogs. Why might the period at the end get the same message in both sentences? We’ll rotate queries and keys, derive the RoPE identity, and test what happens when we move both words together.

[Lecture notes and solved exercises](03/Notes.pdf) · [Jupyter notebook](03/Lab.ipynb) · [Python code](03/Lab.py) · [Interactive example](03/Explorer.html) · [Chapters](03/Chapters.txt) · [Captions](03/Captions.srt)

## 04 · Inside a Transformer Block

What happens after attention delivers a message? Follow two numbers through normalization, causal attention, a feed-forward network and two residual connections. Then turn off each branch and predict what survives.

[Lecture notes and solved exercises](04/Notes.pdf) · [Jupyter notebook](04/Lab.ipynb) · [Python code](04/Lab.py) · [Interactive example](04/Explorer.html) · [Chapters](04/Chapters.txt) · [Captions](04/Captions.srt)

## How to use the files

Download Explorer.html with **Download raw file** and open it locally. The interactive labs work offline. Episodes 02–04 each use one shared experiment with seven scene prompts. For the notebooks, run all cells in order. For scripts, install NumPy with `python3 -m pip install numpy` and run `python3 01/Lab.py` from the repository root, replacing 01 as needed. The PDF notes include derivations and solved problems. The LaTeX sources compile with pdfLaTeX.

[Open Optimization](https://sites.google.com/view/open-optimization/) · Original educational material. The examples use illustrative numbers. Narration uses Bella and Heart from Kokoro.
