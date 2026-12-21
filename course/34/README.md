# Inside a modern transformer block

[Expanded notes](Notes.md) · [Notebook](Lab.ipynb) · [Code](Lab.py) · [Downloadable interactive lab](Explorer.html) · [Captions](Captions.srt)

The sigmoid multiplier lies between zero and one. The activated gate also contains the original input, so its range is different. For a negative input the feature can reverse sign. In the block example, changing from sequential to parallel inputs also alters which normalized features reach this gate.

## Chapters

00:00 01 · Where does the message go?

00:44 02 · Two additions

01:22 03 · A copy at a predictable scale

02:05 04 · Mix across words

02:45 05 · Work inside one row

03:25 06 · Check the shortcut

04:06 07 · From a block to a prediction

04:48 08 · Centering changes the answer

05:51 09 · Where should normalization go?

06:52 10 · What does an activation buy us?

07:53 11 · A gate on a second path

08:47 12 · Make the comparison fair

09:46 13 · Serial or parallel branches?
