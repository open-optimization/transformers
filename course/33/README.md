# How word order enters attention

[Expanded notes](Notes.md) · [Notebook](Lab.ipynb) · [Code](Lab.py) · [Downloadable interactive lab](Explorer.html) · [Captions](Captions.srt)

The signed displacement here is key position minus query position. The cosine term alone cannot distinguish direction. A nonzero sine coefficient exposes sign errors. In cached inference, accidentally using a fresh position zero breaks the identity even though every rotated vector still passes a norm check.

## Chapters

00:00 01 · A swap that changes everything

00:39 02 · What survives a shuffle?

01:23 03 · Put position into an angle

02:02 04 · The angle between them

02:42 05 · Slide the sentence over

03:24 06 · Why the rotations cancel

04:04 07 · More than one clock

04:44 08 · Why not add a position vector?

05:38 09 · A clock added to the input

06:40 10 · A mistake cosine can hide

07:38 11 · Put the pairs in memory

08:39 12 · A test for a cache bug

09:37 13 · Longer is a testable claim
