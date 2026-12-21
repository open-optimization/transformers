# Transformers from first principles

Start with the ambiguous word “seal” and build toward a working decoder block. Each lesson has scene numbers shared by the video, notes, captions and code. All examples use constructed inputs.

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
