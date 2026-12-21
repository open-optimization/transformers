# Train a tokenizer by hand

[Expanded notes](Notes.md) · [Notebook](Lab.ipynb) · [Code](Lab.py) · [Downloadable interactive lab](Explorer.html) · [Captions](Captions.srt)

The objective here is a greedy reduction in positions. It is not the language model loss. In particular, the model may find a frequent composite token difficult to predict. Freeze merge order before evaluation and report token counts on a separate corpus. A decoder needs only bytes per ID, while the encoder needs the priorities as well.

## Chapters

00:00 01 · A dictionary with three empty slots

00:58 02 · Where can a merge happen?

01:54 03 · Count every neighbor

02:43 04 · A deterministic tie break

03:39 05 · Build a longer prefix

04:35 06 · Spend the last slot

05:27 07 · Encode something new

06:19 08 · When occurrences overlap

07:11 09 · Read the training loop

08:12 10 · What needs to travel with a model?

09:14 11 · An unseen word challenge
