# Multiple heads and the cost of context

[Expanded notes](Notes.md) · [Notebook](Lab.ipynb) · [Code](Lab.py) · [Downloadable interactive lab](Explorer.html) · [Captions](Captions.srt)

The model has eight key and value heads, a width of 128 per head, a two-byte format, a 4096-token history and 1024-token local windows. Each local layer saves 12 MiB relative to a full grouped layer. This assumes physical eviction. Merely masking old entries in a full allocation does not save those bytes.

## Chapters

00:00 01 · Two clues in one sentence

00:40 02 · One set of weights

01:14 03 · A budget for each head

01:51 04 · Where the weights come from

02:31 05 · Learning the two views

03:15 06 · Putting the pieces together

03:53 07 · Check the dimensions

04:32 08 · What can a decoder keep?

05:30 09 · Price the cache

06:26 10 · Share the library of keys

07:25 11 · A controlled comparison

08:25 12 · Another lever is distance

09:27 13 · Measure the right savings
