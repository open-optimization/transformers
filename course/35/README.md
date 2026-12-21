# Design a transformer on a budget

[Expanded notes](Notes.md) · [Notebook](Lab.ipynb) · [Code](Lab.py) · [Downloadable interactive lab](Explorer.html) · [Captions](Captions.srt)

The constant term contains six blocks, each priced at twelve times width squared, plus thirteen gain vectors of length 256. Every new tied token costs one row. Counting the same matrix twice in a parameter report would falsely reject an architecture that fits. Conversely, two matrices initialized identically do not share updates unless the parameter object is actually shared.

## Chapters

00:00 01 · Seven million parameters

01:04 02 · Start with attention

02:02 03 · Price the other branch

03:02 04 · The vocabulary decides it

04:05 05 · Depth versus width

05:03 06 · Which model wins?

06:08 07 · Diagnose a bad softmax

07:11 08 · Control the common offset

08:13 09 · Control the spread

09:16 10 · A decision you can defend
