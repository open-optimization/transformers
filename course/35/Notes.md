# 3.5 · Design a transformer on a budget

[Notebook](Lab.ipynb) · [Python](Lab.py) · [Scene transcript](Transcript.md) · [Interactive exercise](Explorer.html)

## Fit a model under seven million

The constant term contains six blocks, each priced at twelve times width squared, plus thirteen gain vectors of length 256. Every new tied token costs one row. Counting the same matrix twice in a parameter report would falsely reject an architecture that fits. Conversely, two matrices initialized identically do not share updates unless the parameter object is actually shared.

**Try it.** Which vocabulary size is the largest feasible one with tying?

<details><summary>Worked answer</summary>

Subtract 4,721,920 from seven million and divide by 256. Rounding down gives 8898 rows. The remaining 192 parameters cannot accommodate another row.

</details>

## 00:00 01 · Seven million parameters

$$
N\le7{,}000{,}000
$$

You've got room for seven million trainable numbers. A colleague proposes a decoder with a vocabulary of eight thousand one hundred ninety two, a width of two hundred fifty six, and six blocks. Can we build it? A single design decision will change the answer.

Use four ordinary attention heads of width sixty four. Use a feed forward network that expands to four times the model width. We'll omit biases, use rotary positions with fixed frequencies, and include two learned normalization scales per block plus one final scale vector.

Let's keep three accounts. The repeating matrices in each block, the parameters that connect the model to its vocabulary, and the smaller normalization terms. We'll add them up, then check our arithmetic against a real module in the lab.

## 01:04 02 · Start with attention

$$
N_A=4d^2
$$

Every token arrives with two hundred fifty six features. Four heads each need sixty four query coordinates. Put all four query maps side by side. We get one square matrix. Repeat for keys and values. We've spent three squares of the width so far.

Concatenating the heads gives us the same total width again. The output map needs a fourth square. Multiply four by two hundred fifty six squared and we get two hundred sixty two thousand one hundred forty four parameters for attention in each block.

What if we used eight heads with thirty two coordinates each? The count stays the same because the total projection width stays fixed. The number of separate score tables doubles. That can change memory traffic, kernel choices and the behaviors different heads can learn.

## 02:02 03 · Price the other branch

$$
N_F=2d(4d)=8d^2
$$

Each feed forward matrix has two hundred fifty six times a thousand twenty four entries. Count both directions. Together they're twice as large as all four attention maps combined. This is an easy cost to miss when most of the diagrams focus on attention.

Adding the two branches gives seven hundred eighty six thousand four hundred thirty two entries per block. With six independent blocks, multiply by six. Reusing a class in code doesn't share its weights if we instantiate it six times.

A gated alternative requires three matrices. Matching the budget exactly would ask for eight thirds of two hundred fifty six hidden units. That isn't an integer. Rounding to a convenient hardware multiple changes the count. Recompute the budget after rounding rather than assuming equality.

## 03:02 04 · The vocabulary decides it

$$
N_{\rm tied}=12Ld^2+Vd+(2L+1)d
$$

Each vocabulary item needs a vector with two hundred fifty six features. That's a little over two million entries. A separate classifier predicting a score for every vocabulary item would need another table of exactly the same size. We're over the limit if we keep both.

Instead, reuse the embedding weights to score the final representation against every token vector. This is called weight tying. We store one parameter object and use it twice. Now add thirteen normalization vectors, each of length two hundred fifty six.

The tied version fits. The untied one needs nearly nine million parameters. In the lab, compare the storage and the parameter identities. Two independent tensors that happen to start with the same numbers can drift apart. We want a single parameter receiving gradients from both uses.

## 04:05 05 · Depth versus width

$$
Ld^2\approx{\rm constant}
$$

Suppose our main constraint is the repeating block budget. Double the layer count. To keep that part of the model roughly fixed, should we cut the width in half? Try substituting that choice in the expression. Width appears twice in each matrix.

The better starting point is to divide by the square root of two. We get about a hundred eighty one. That number may be awkward for splitting into heads. And the vocabulary account just shrank as well. A fair comparison has to revisit both.

A deeper model has more sequential steps for each generated token. A wider one may use larger matrix operations more efficiently. The width divided by the number of layers is a useful description, but there's no single ratio that solves this trade for every processor and task.

## 05:03 06 · Which model wins?

$$
{\rm compare}\quad L_{\rm val},\ t_{\rm step},\ M_{\rm peak}
$$

To find out, compare candidates on the same held out documents. Record training tokens, compute, peak memory and time per update. Match what you can and report the differences. A winner after a fixed number of steps might lose after a fixed number of hours.

Try a controlled change. During training, randomly zero ten percent of selected activations and rescale the survivors to preserve their expectation. Turn that randomness off for evaluation. Does validation improve? A tiny repeated dataset and a huge stream of fresh text can give different answers.

Decoupled weight decay shrinks selected weights by a factor that depends on both the decay coefficient and the learning rate. Changing the learning rate schedule therefore changes the cumulative shrinkage. Record both settings. Otherwise you can easily credit the wrong intervention.

## 06:08 07 · Diagnose a bad softmax

$$
\frac{e^{z_i-c}}{\sum_j e^{z_j-c}}=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

Now the training log reports an undefined loss. Start with two output scores, a thousand and a thousand and one. Exponentiating either directly in single precision overflows. But their probabilities are completely ordinary. What can we subtract without changing the distribution?

Subtract the maximum from both. The exponentials are now at most one, and the largest equals one. The common scaling factor cancels. The second probability is about seventy three percent. Use a stable log softmax when you need the loss.

Try a different pair, zero and a hundred. Subtracting the maximum prevents overflow, but the distribution remains extremely sharp. That's a large difference between scores. A common shift can't change it. Check the spread of the scores separately from their overall level.

## 07:11 08 · Control the common offset

$$
L_z=\lambda\Big(\log\sum_j e^{z_j}\Big)^2
$$

Two equal scores give equal probabilities regardless of their common value. The logarithm of the sum of their exponentials does care about that value. With two zeros, it equals the natural logarithm of two. Add ten to both scores and it increases by ten.

An auxiliary term called z loss penalizes the square of this log normalizer, scaled by a coefficient. This changes the training objective. It discourages the normalizer from drifting far from zero even when ordinary cross entropy is indifferent to a common shift.

That's different from merely subtracting the maximum during computation. If you implement the penalty from shifted scores, add the maximum back when recovering the log normalizer. Otherwise you've removed exactly the common shift the penalty was supposed to observe.

## 08:13 09 · Control the spread

$$
s_{\rm capped}=c\tanh(s/c)
$$

Inside attention, the raw dot product is the product of the two vector lengths and the cosine of the angle. Even if directions stay fixed, growing lengths can create large score gaps. Normalizing queries and keys before their dot product is one way to address that mechanism.

Another technique smoothly limits the score itself. Divide by a positive cap, apply the hyperbolic tangent, then multiply back. Near zero the slope is about one. With a cap of ten, a score of a hundred ends up very close to ten.

Here's a subtle implementation error. If you apply that cap after setting forbidden scores to negative infinity, those entries turn into finite negative numbers. They can receive weight again. Cap the valid scores first, then apply the mask. Include a future token test in your implementation.

## 09:16 10 · A decision you can defend

$$
7{,}000{,}000-6{,}819{,}072=180{,}928
$$

Back to our budget. We have a hundred eighty thousand nine hundred twenty eight parameters left. Could we add another thousand vocabulary entries? Each new row costs two hundred fifty six numbers even with tying. The extra entries would put us over budget.

Divide the remaining allowance by the width and round down. We can add seven hundred six rows. That leaves a hundred ninety two numbers. Before you spend them, measure whether those extra tokens actually shorten the sequences you care about.

The lab builds the proposed model, checks the count, runs a small forward pass and changes a future token to test causality. Those tests answer different questions. A model can fit the budget, preserve causality and still train poorly. That's where a controlled experiment begins.

