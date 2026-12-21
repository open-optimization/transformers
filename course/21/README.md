# Tensors without the guesswork

[Expanded notes](Notes.md) · [Notebook](Lab.ipynb) · [Code](Lab.py) · [Downloadable interactive lab](Explorer.html) · [Captions](Captions.srt)

Take a tensor with two sequences and width eight. Logical payload counts entries. Physical storage counts distinct allocations. A zero-stride expansion can use the same source location for many logical entries. Cloning an expanded view materializes those entries. In the other direction, a single narrow view can keep the original allocation alive.

## Chapters

00:00 01 · Two shapes, one allocation

01:02 02 · Build a tensor

02:05 03 · Read the address

03:02 04 · Swap the instructions

04:02 05 · A slice with gaps

05:04 06 · When flattening costs memory

06:07 07 · Broadcast one bias vector

07:06 08 · Name the axes

08:10 09 · Split and rejoin heads

09:10 10 · The memory bill
