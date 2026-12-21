# 2.3 · What backward actually computes

[Notebook](Lab.ipynb) · [Python](Lab.py) · [Scene transcript](Transcript.md) · [Interactive exercise](Explorer.html)

## Step length versus loss

The prediction after a simultaneous update is 7 minus 20 times the step length. Subtracting the target gives an error of 2 minus 20 times the step. Squaring and halving gives the curve in this experiment. The Hessian has rank one because there is only one independent example. Many parameter pairs therefore attain the same minimum.

**Try it.** What range of positive steps improves the starting point?

<details><summary>Worked answer</summary>

Require the absolute error to be smaller than two. This yields 0 < rate < 0.2, with the exact fit at 0.1. At 0.2 the error has the same size but the opposite sign.

</details>

## 00:00 01 · One mistake, two causes

$$
\hat y=wx+b
$$

A tiny model predicts seven when the answer should be five. We can lower its prediction by reducing either the weight or the bias. Which change buys us more improvement for the same small adjustment? We'll answer that before touching automatic differentiation.

The prediction is the input times the weight, plus the bias. Our input is three, the weight is two, and the bias is one. Compare the result with the target. A positive error means the prediction was too large.

Increase the weight by one hundredth. The prediction goes up by three hundredths. Increasing the bias by the same amount moves the prediction by only one hundredth. We've found two sensitivities of the output. Training needs sensitivities of the loss.

## 01:03 02 · Choose the loss

$$
L=\tfrac12(\hat y-y)^2
$$

Square the error, then divide by two. We chose that factor so the derivative is particularly simple. The derivative with respect to the prediction is just the error itself. At our starting point the slope is two.

Trace the path to the weight. A small weight change is amplified by three on the way to the prediction. The prediction change is amplified locally by two on the way to the loss. Multiply those factors. Our weight gradient is six.

The bias path has a multiplier of one, so its gradient is two. If an earlier layer had produced the input, what signal would it receive? Multiply by the current weight of two. That gives four. We have a complete backward pass.

## 02:00 03 · Test a derivative numerically

$$
g_h=\frac{L(w+h)-L(w-h)}{2h}
$$

Let's check the answer without calculus. Move the weight a hundredth to the right. The error becomes two point zero three. Half its square is two point zero six zero four five. Keep the original input and bias fixed.

Move the same distance to the left instead. The error is one point nine seven. Subtract the two losses and divide by the total distance between the weights. The numerator is point twelve. The denominator is point zero two.

We recover six exactly in real arithmetic because the loss here is quadratic. For more complicated functions this is an approximation. A step that's too large mixes in curvature. A step that's too small can disappear when floating point numbers are rounded.

## 02:59 04 · Let PyTorch do the bookkeeping

$$
\nabla_{w,b} L=(6,2)
$$

Create floating point tensors for the weight and bias with gradient tracking enabled. They are leaves, the starting points of the recorded computation. Build the prediction and loss using ordinary tensor operations. PyTorch records how to propagate derivatives through those operations.

Call backward on the scalar loss. Then read the gradient attributes on the leaves. You should see six and two. We didn't ask the framework to choose a new weight. Backward calculated a direction. The optimizer will decide how far to move.

Rebuild the loss at the same parameter values and call backward again without clearing anything. What gradients appear now? Twelve and four. PyTorch accumulates contributions into the leaves. Accidentally keeping yesterday's gradient is a surprisingly easy way to break a training loop.

## 04:05 05 · When paths meet

$$
z=w^2+w,\qquad z'=2w+1
$$

For a different kind of accumulation, use the same weight three times inside one calculation. Multiply it by itself, then add it once more. If we nudge the original weight, both inputs of the multiplication change, along with the final addition.

The left input contributes the value of the right input. The right input contributes the value of the left. The direct path adds one more. At two, the derivative is five. Forgetting one route would give the wrong answer even in a single pass.

This is what happens to an embedding row when the same word occurs several times. Every use can contribute a different gradient. Sharing the parameter means those contributions meet. Clearing gradients between independent updates is different from discarding paths inside one computation.

## 05:08 06 · A layer with many outputs

$$
Y=XW,\qquad G_{ij}=\partial L/\partial Y_{ij}
$$

Replace the single number with a matrix product. Each row of the input is one example. Each column of the weight matrix makes one output feature. The rest of the network has already told us how much the final loss cares about each output.

Call that table of sensitivities G. It has the same shape as the output. Our job is to return two tables. One must have the shape of the input. The other must have the shape of the weights. Write those target shapes down before you multiply anything.

Here's a useful trick. Keep all three dimensions different when testing. If they're all equal, many incorrect transposes will run without an error. A two by three matrix meeting a three by five matrix exposes the mistake almost immediately.

## 06:09 07 · Follow one weight

$$
\frac{\partial L}{\partial W_{ab}}=\sum_i X_{ia}G_{ib}
$$

Focus on one entry of the weight matrix. It affects output column b in every example. For example i, the local multiplier is the input feature in column a. Multiply that feature by the upstream signal at the affected output.

Suppose two examples supply inputs three and one for that feature. Their upstream signals are two and negative one. The contributions are six and negative one. Add them. That one shared weight should receive a gradient of five.

Do this for every input feature and output column together. We get the transpose of the input times G. The example index disappears because we summed over examples. If the loss was already averaged, G includes that factor. Don't divide by the batch size again.

## 07:11 08 · Return the input signal

$$
\frac{\partial L}{\partial X}=GW^\top
$$

A single input entry influences every output feature in its own row. This time we hold the example fixed and sum over output columns. Each path picks up one weight from the corresponding row of the weight matrix.

Multiply G by the transpose of the weights. Check the shape. We've recovered one signal per input entry. That's exactly what the preceding layer needs. If the input is fixed data with no gradient requested, this product may be unnecessary.

Now count the work. The forward product and both backward products use the same three dimensions in different orders. Each costs about two times their product. That's the source of the factor of six in our training estimate when both derivatives are needed.

## 08:10 09 · Take one step

$$
w^+=w-\eta g_w,\qquad b^+=b-\eta g_b
$$

Go back to our original prediction of seven. Choose a learning rate of five hundredths. Subtract the rate times each gradient from its parameter. Use the original gradients six and two. The new weight is one point seven and the bias is point nine.

Evaluate again. Three times one point seven plus point nine gives six. The error is one, and our loss has fallen from two to one half. Would a larger step always do better? Try a learning rate of one quarter.

Now the weight is one half and the bias is one half. The output falls all the way to two. We overshot the target and made the loss larger. A correct gradient describes local change. It cannot choose a safe step length for us.

## 09:08 10 · A reproducible gradient check

$$
L=\sum_{ij}Y_{ij}G_{ij}
$$

In the lab, make a random matrix G, multiply it entry by entry with the output, and sum. This trick deliberately constructs a scalar whose derivative with respect to each output is the corresponding entry of G. We know the upstream signal before we start.

Compare both hand derived products against PyTorch with a numerical tolerance. Change the shapes. Make one dimension equal to one and repeat. For a separate check, perturb a single weight in double precision and compare the centered difference with the automatic result.

You've now tested the calculation that drives learning. In the next episode we'll give those gradients a real job. We'll train on a short sequence of tokens, save everything needed to continue, and see whether a restarted run takes the same next step.

