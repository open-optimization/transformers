# 2.2 · Will the model fit?

[Notebook](Lab.ipynb) · [Python](Lab.py) · [Scene transcript](Transcript.md) · [Interactive exercise](Explorer.html)

## Find the bottleneck

We count one read of every input and weight and one write per result. A fused implementation may eliminate an intermediate write, while tiling can reload an operand. Specify the boundary before interpreting arithmetic intensity. The lower bound for elapsed time is the larger of the ideal compute time and transfer time.

**Try it.** At which integer row count does the 4096-wide example first exceed 50 FLOP per byte?

<details><summary>Worked answer</summary>

Solve 4096m/(4096+2m) greater than 50. The threshold is 204800/3996, slightly above 51. The first integer is 52.

</details>

## 00:00 01 · Two machines, two promises

$$
{\rm time}\ge\max(F/P,\ B/W)
$$

Imagine renting a machine to run a language model. One listing promises twice as many calculations per second. The other moves twice as many bytes per second. Which would you choose? The answer can change halfway through the very same request.

When the model reads your prompt, it can handle many positions together. When it writes one new token for a single user, it may need to read an enormous set of weights for that one position. The hardware sees quite different jobs.

We'll make two estimates. Divide the arithmetic by the fastest possible calculation rate. Divide the bytes that must move by the fastest possible transfer rate. Even if these overlap perfectly, the slower job puts a floor under the total time.

## 01:02 02 · Count one output first

$$
C_{ij}=\sum_{k=1}^{4} A_{ik}B_{kj}
$$

Start with one row containing four entries and one column of the same length. Multiply matching pairs. That's four products. Add them together. That takes three additions. We did seven pieces of arithmetic to produce one number.

Hardware descriptions often count a fused multiply and add as two floating point operations, even though a single instruction can perform both. If we start with a zero accumulator and count four such updates, we report eight operations.

We'll use that second convention throughout. The distinction shrinks for long rows, but it matters when checking examples by hand. Always state the convention when comparing measurements. A count of arithmetic operations is different from a count of instructions or clock cycles.

## 02:02 03 · Scale up to a matrix

$$
F\approx 2mkn
$$

Take six input rows, four features in each, and five output features. How many dot products are needed? Each row meets five columns. Thirty outputs, each costing about eight operations, give a total of two hundred forty.

Hold the weight matrix fixed and add a second identical batch. We've doubled the arithmetic, but we still have the same twenty parameters. This is the distinction between storing the model and running it on a particular workload.

In a transformer, a linear map often processes every position in every sequence independently. Fold batch and time into one row count for this estimate. That trick does not mean positions can attend to other sentences. It's simply a way to count repeated applications of one map.

## 03:02 04 · Count the bytes

$$
B_{\min}=s(mk+kn+mn)
$$

Consider a deliberately optimistic memory model. Read the input once. Read the weights once. Write the output once. Assume nothing starts in fast memory and we never need to read a partial result from slow memory. That gives seventy four numbers.

Using two bytes per number, the minimum traffic under those assumptions is a hundred forty eight bytes. Our arithmetic estimate was two hundred forty. Divide those quantities. We're doing a little over one and a half operations for every byte moved.

That's arithmetic intensity. The number depends on which memory boundary we're measuring. If a weight stays in a cache between calls, the traffic across the external memory interface can change. An accounting model needs a clearly named boundary to be useful.

## 04:02 05 · A machine on paper

$$
I_*=\frac{100\times10^{12}}{2\times10^{12}}=50
$$

Let's invent a machine that can sustain at most a hundred trillion operations per second and move two trillion bytes per second. Divide the first rate by the second. At fifty operations per byte, the two idealized times are equal.

For a kernel performing ten operations per byte, multiplying by our bandwidth gives twenty trillion operations per second. Even a perfect implementation can't feed the arithmetic units quickly enough to reach a hundred under those conditions. We'd call that bandwidth limited.

At a hundred operations per byte, bandwidth alone would allow two hundred trillion operations per second. But the arithmetic hardware tops out at a hundred. Plot the lower of those two ceilings and you get the familiar roofline shape. It's a bound, not a measurement.

## 05:03 06 · One token or many?

$$
I(m)=\frac{2md^2}{2(d^2+2md)}
$$

Consider a square weight matrix with four thousand ninety six rows and columns. With two byte weights and one input row, every weight costs two bytes to read and participates in one multiplication and addition. That's about one operation per byte.

Now process a hundred twenty eight positions together. Each weight can contribute to a hundred twenty eight outputs before being discarded. The input and output also take space. Put them back into the denominator and the result is about a hundred twenty operations per byte.

On our imaginary machine, those cases fall on opposite sides of the dividing line. Batching independent requests can help reuse the weights. You can't batch future tokens from a single ordinary decoding stream in the same way because their identities aren't known yet.

## 06:05 07 · The attention exception

$$
F_{\rm mix}\approx4BT^2d
$$

The projection layers scale linearly with sequence length. Attention adds another cost. In one head each query meets every key in a dense calculation. For a sequence of length T, that's T squared dot products, each using the head width.

Sum across all heads and multiply by the batch size. Then mix the values with the attention weights. That second matrix product contributes about the same amount of arithmetic. Together the two products give the expression on screen, excluding softmax.

Double the context and these dense products grow by a factor of four. A causal implementation can skip roughly half the pairs at long lengths if the kernel actually avoids them. Filling half an already computed matrix with hidden values doesn't recover the work.

## 07:06 08 · A training estimate

$$
F_{\rm train}\approx6ND
$$

During training a typical dense linear map performs three major products. The forward operation, the gradient with respect to the input, and the gradient with respect to the weights. Each costs about twice the parameter count per token. We'll derive both backward products next.

Try a hundred million participating parameters and a billion training tokens. Multiply by six. At a sustained twenty trillion operations per second, divide the resulting work by that rate. How many hours would you reserve before adding overhead?

Thirty thousand seconds is eight and a third hours. This approximation omits some attention work, embedding details and the optimizer. It can miss recomputation and communication. Use it to catch an order of magnitude mistake before committing to a more careful benchmark.

## 08:13 09 · Will it fit in memory?

$$
M_{\rm state}=N(4+4+4+4)
$$

Suppose we keep one single precision parameter and one single precision gradient for every entry. That's eight bytes. An adaptive optimizer may also store a running first moment and second moment in single precision. Add another eight.

A hundred million such entries now need one point six billion bytes. A machine with exactly that much available would be a poor choice. We still need intermediate activations, temporary workspaces, and potentially some extra copies while performing an update.

Mixed precision changes the bill depending on which copies you keep. Measure peak allocation during an actual training step, including the first optimizer update when its state may appear. An inference run without gradients will tell you very little about that peak.

## 09:14 10 · Time the right operation

$$
{\rm achieved\ rate}=F/t
$$

Run the lab first on a matrix that fits comfortably. Warm up the operation before timing. Create inputs outside the timed loop if you're measuring multiplication alone. If you care about end to end latency, include transfers and say so.

An accelerator can let the host continue before the work finishes. Synchronize the right device at the boundaries of the measurement or use device events. Repeat the experiment and report a typical time along with the dimensions and data type.

Return to our two machines. Estimate the intensity using the actual shapes, then measure whether the suspected bottleneck moves when you change the batch size. That's a more useful answer than a single claim that one processor is faster. Next we'll open up the backward pass.

