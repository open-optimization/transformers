# 2.4 · Train, save and restart a model

[Notebook](Lab.ipynb) · [Python](Lab.py) · [Scene transcript](Transcript.md) · [Interactive exercise](Explorer.html)

## Change the ambiguous transition

Here half the inputs are zeros and the other inputs have deterministic successors. The best possible expected log loss is half the entropy of the transition after zero. To change the slider distribution in the lab, alternate zeros with independently sampled ones and twos. The original periodic two-token predictability then need not hold.

**Try it.** Why can validation loss agree immediately after an incomplete restore?

<details><summary>Worked answer</summary>

The forward calculation uses the weights, independently of the stored gradient moments. The first mismatch appears when the next update uses those moments. Compare batch IDs, losses and post-update parameters separately.

</details>

## 00:00 01 · The interrupted experiment

$$
{\rm step}\ 20\longrightarrow21
$$

Imagine your training job stops just before the twenty first update. You saved the weights, so you load them and continue. The next loss looks familiar. But a few steps later your model is different. Which part of the experiment went missing?

We're going to reproduce that interruption on purpose with a model small enough to run on a laptop. We'll compare two copies after one more step, looking all the way down to the parameters rather than trusting a rounded loss on screen.

To make the comparison fair, we need to know exactly what goes into a training step. Start with a sequence, a rule for choosing examples, and a model that predicts the next integer from the current one.

## 00:58 02 · Three tokens are enough

$$
P(x_{t+1}=j\mid x_t=i)
$$

Write zero, one, zero, two, and repeat that pattern. After one, the next token is zero. After two, it's also zero. But what comes after zero? Sometimes one and sometimes two. Look back one extra place and you could tell which.

We'll intentionally give the model only the current token. That's called a bigram model. Even with perfect training, this model can't distinguish the two kinds of zero. The data contain a pattern that our chosen inputs have hidden.

Build an embedding table with three rows and three columns. Row i stores three raw scores for what might follow i. The whole model has nine trainable numbers. In PyTorch, assigning that embedding to a module attribute registers its parameters for the optimizer.

## 01:58 03 · Make a batch

$$
y_{bt}=x_{b,t+1}\quad\text{in the source stream}
$$

Pick a starting position with room for five tokens. Slice the first four for input. Slice the last four for targets. The two windows overlap almost completely. That overlap is precisely what lines up the question and answer in each column.

If our window starts at the beginning of the pattern, here's what we get. For the last input, two, the corresponding target is zero. Draw several starting positions with a seeded generator and stack the rows together.

Looking up all those inputs adds a vocabulary axis to the result. For the loss, combine batch and time into one long list of predictions. Flatten the targets in exactly the same order. Shuffling either list independently would create a perfectly valid shape and meaningless supervision.

## 02:57 04 · The first loss

$$
L=-z_y+\log\sum_j e^{z_j}
$$

Initialize our table to zero. That's safe for this simple lookup model, where each entry can receive a different signal. Don't copy that choice blindly into a hidden layer with interchangeable units. They can remain stuck learning identical features.

With three tied scores, the correct token gets one third probability. The negative log of a third is about one point one. If the first loss in the lab is very different, stop and inspect initialization and labels before running a thousand steps.

Pass the raw scores directly to cross entropy. It computes the log normalization internally. If you apply softmax first, the loss treats those probabilities as another set of scores. Try a strongly preferred correct class and see how much that second transformation changes the result.

## 04:01 05 · The update loop

$$
g_t=\nabla L(\theta_t)
$$

Start each independent update by clearing old gradients. Run the model on the batch and compute a scalar loss. If you log that number now, label it as the loss before the update. It describes the parameters that produced the predictions.

Call backward, then step the optimizer. The simplest rule subtracts a learning rate times the gradient. Our experiment uses Adam, which tracks a smoothed gradient and a smoothed square of the gradient for each entry. These histories affect how far we move.

Early in training, both averages started at zero. Bias corrections depend on how many steps have elapsed. If you restore only the weights, you reset the averages and the clock. That's one possible explanation for our mysterious restart.

## 05:00 06 · How low can it go?

$$
L_{\inf}=\tfrac12\log2\approx0.347
$$

Before we train, let's predict the best possible average loss on a balanced cycle. Half the positions have an input of one or two. At those positions the next token is always zero. We can make the correct probability arbitrarily close to one.

The other half have input zero. The best this model can do on the full balanced pattern is split its probability equally between one and two. Each of those positions then costs the natural logarithm of two. Average the two halves.

We get about point three five. A sampled batch may dip below that number. Evaluate a complete cycle before claiming a breakthrough. If you let the model read the previous two tokens, the ambiguity disappears and the theoretical limit changes.

## 05:58 07 · Bigger streams

$$
{\rm valid\ starts}=N-T
$$

For a stream of length N, each window needs T inputs plus one final target. Starting at zero, the last legal starting index is N minus T minus one. That's N minus T choices. This is a good place to test the shortest valid file.

For large files, map an array of token identifiers from disk rather than reading the whole file into memory at startup. Fetch just the requested windows. Random access can still cause expensive page reads, so benchmark the loading path with realistic batch sizes.

Keep an eye on the time the accelerator spends waiting for input. Preparing the next batch while computing the current one can help. Additional workers introduce their own random state and prefetch queues, which complicate an exact restart. Our controlled example uses one generator.

## 07:03 08 · Precision is a choice

$$
{\rm fp16}:\ 5+10+1,\quad{\rm bf16}:\ 8+7+1
$$

When memory becomes tight, we can perform selected operations at lower precision. Standard half precision uses five exponent bits, ten explicit fraction bits and a sign bit. Small gradients can round to zero. Large values can overflow even when the final answer would be reasonable.

Brain floating point uses eight exponent bits and only seven explicit fraction bits. That gives a wider range with coarser spacing near one. Try adding one thousandth to one in both formats. Check which format keeps a visible change.

Automatic mixed precision selects formats by operation. Loss scaling can protect small gradients in half precision. Undo the scale before clipping or interpreting those gradients. When using a dynamic scaler, save its state too. We'll keep our restart experiment in single precision on the processor.

## 08:11 09 · What belongs in a checkpoint?

$$
S_t=(\theta_t,m_t,v_t,t,\text{RNG})
$$

At the end of step twenty, save the model state dictionary and the optimizer state dictionary. Save the step count and the configuration needed to rebuild both objects. If you're keeping an in memory snapshot, make a deep copy so future changes can't alter it.

Save the generator that chooses the next starting indices. A seed alone recreates the beginning of its sequence. We want the point we've reached. In a larger model, include random streams used for dropout, the scheduler state and the data position.

Create new objects. Restore the state, then sample the next batch. Compare the indices with the uninterrupted run before comparing any loss. If the inputs already differ, the optimizer isn't the first thing to investigate.

## 09:11 10 · A test stronger than a graph

$$
\max_i\lvert\theta_i^A-\theta_i^B\rvert
$$

Both copies should see the same next batch. With the same weights, their losses before the step should match. Here's the interesting part. Even a broken restart that forgot all of Adam's history can pass those two tests. The failure hasn't happened yet.

Apply one update and compare every entry in both tables. The lab checks exact equality for this controlled run, then repeats with fresh optimizer state. Watch for the first nonzero difference. You've isolated the contribution of the optimizer's memory.

On other hardware or with different software versions, identical seeds don't guarantee identical arithmetic. Decide which tolerances are meaningful for the experiment. We've now trained a model whose limits we can calculate. The next question is how to give it access to more than one word.

