# What backward actually computes

[Expanded notes](Notes.md) · [Notebook](Lab.ipynb) · [Code](Lab.py) · [Downloadable interactive lab](Explorer.html) · [Captions](Captions.srt)

The prediction after a simultaneous update is 7 minus 20 times the step length. Subtracting the target gives an error of 2 minus 20 times the step. Squaring and halving gives the curve in this experiment. The Hessian has rank one because there is only one independent example. Many parameter pairs therefore attain the same minimum.

## Chapters

00:00 01 · One mistake, two causes

01:03 02 · Choose the loss

02:00 03 · Test a derivative numerically

02:59 04 · Let PyTorch do the bookkeeping

04:05 05 · When paths meet

05:08 06 · A layer with many outputs

06:09 07 · Follow one weight

07:11 08 · Return the input signal

08:10 09 · Take one step

09:08 10 · A reproducible gradient check
