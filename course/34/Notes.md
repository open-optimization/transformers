# 3.4 · Inside a modern transformer block

[Notebook](Lab.ipynb) · [Python](Lab.py) · [Scene transcript](Transcript.md) · [Interactive exercise](Explorer.html)

## A gated hidden feature

The sigmoid multiplier lies between zero and one. The activated gate also contains the original input, so its range is different. For a negative input the feature can reverse sign. In the block example, changing from sequential to parallel inputs also alters which normalized features reach this gate.

**Try it.** At width 768 what gated hidden dimension matches an ordinary network with width 3072?

<details><summary>Worked answer</summary>

Set 3×768×h equal to 2×768×3072. The result is 2048. The equality counts matrix parameters only and assumes no biases.

</details>

## 00:00 01 · Where does the message go?

$$
y=x+\Delta x
$$

The seal swam. By the time we reach swam, attention can bring in a clue from seal. Now what happens to the information we already had about swimming?

Imagine replacing the entire entry for swam with whatever the other words sent over. That sounds like a pretty easy way to forget something.

A transformer gives the old information a direct path forward. The new message gets added along the way.

Let's follow two numbers through a whole block. By the end, you'll be able to turn off half the block, and predict exactly what survives.

## 00:44 02 · Two additions

$$
y=u+f(\operatorname{Norm}(u))
$$

Here's our route. We're using a decoder with normalization before each branch. You'll hear this called a pre norm block.

First, attention reads across the allowed words. Each position gets an update. Add that update to the original row.

Then a small neural network works on each updated row separately. All the positions use the same network, but this time there's no looking across the sentence.

Add its answer too. Those two additions are called residual connections. Let's slow down and put numbers on both of them.

## 01:22 03 · A copy at a predictable scale

$$
\operatorname{RMSNorm}(x)=g\odot x/\sqrt{r^2+\varepsilon}
$$

Start the row for swam at three, four. Before attention reads it, we'll rescale a copy using root mean square normalization.

Square the entries. Nine and sixteen. Their average is twelve and a half. Take the square root, and we get about three point five four.

Divide both entries by that number. The result is about point eight five, one point one three. The original three and four are still on the direct path.

We'll use unit gains and leave out the tiny stabilizing constant for this nonzero example. In code we add that constant before the square root so even an all zero row is safe.

## 02:05 04 · Mix across words

$$
u=(3,4)+(1,1)=(4,5)
$$

Now let's zoom in on the attention branch. Imagine we've already projected our normalized rows into values. We'll pick simple values and scores to make the arithmetic visible.

Give the three words weights of one quarter, one half, and one quarter. The middle word, seal, sends the pair two, zero.

The first word sends zero, zero. Swam itself sends zero, four. Take the weighted sum. We get one from seal, and one from swam.

With an identity output projection, the message is one, one. Add it to three, four. Our working row is now four, five.

## 02:45 05 · Work inside one row

$$
(z_1^+,z_2^+-z_3^+)\approx(0.883,0.221)
$$

The second branch starts from four, five. Normalize again. The new root mean square is the square root of twenty point five.

Call those normalized entries a and b. For our little network, make three hidden features. Take a, b minus a, and a minus b.

Now use a rectifier. It keeps positive numbers and clips negative ones to zero. Since b is bigger, the third feature vanishes.

Project back to two numbers. We'll keep the first feature and subtract the third from the second. Our update is about point eight eight, point two two.

## 03:25 06 · Check the shortcut

$$
W_2=0,\quad W^O=0\quad\Longrightarrow\quad y=x
$$

Add that update to four, five. We finish at about four point eight eight, five point two two. We started with two numbers, and we still have two.

Here's a quick check. If we set the last projection of the little network to zero, and there's no bias, what's left?

We get four, five. Attention still made its contribution. Now set the attention output projection to zero as well.

We're back at three, four. Both branches can compute all they want. If neither writes anything back, this block passes the input through unchanged.

## 04:06 07 · From a block to a prediction

$$
p_i=\exp(z_i)\Big/\sum_{j}\exp(z_j)
$$

Stack another block on top. Its attention can now read rows that already contain clues from neighboring words. That's how information can travel in stages.

In our decoder, after the last block, we normalize once more. A final linear map gives one score for each token in the vocabulary.

Suppose our whole vocabulary had just two possible endings. If upstream beats away by the natural log of three, softmax gives upstream three quarters of the probability.

Now that we can trace a complete block, we can change one design choice at a time. Which choices are worth keeping?

## 04:48 08 · Centering changes the answer

$$
{\rm LN}(x)=g\odot\frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}}+b
$$

Consider the original numbers three and four again. Layer normalization first subtracts the mean, which is three and a half. The centered entries are negative one half and positive one half. Their population standard deviation is one half. Ignore the stabilizer for these nonconstant rows.

Divide through. With unit gains and zero biases we get negative one and positive one. Add a hundred to both inputs and repeat. Centering removes that shift exactly. Compare this to the positive pair produced by root mean square normalization earlier.

Root mean square normalization leaves the common offset in the direction of the vector. It also avoids computing a separate mean for centering. Whether this saves noticeable time depends on the kernel. The two operations have different mathematical behavior even if they take exactly the same time.

## 05:51 09 · Where should normalization go?

$$
x+F(N(x))\quad\text{versus}\quad N(x+F(x))
$$

In our block the branch reads a normalized copy. Set the branch output to zero and the shortcut carries the whole input forward. Now move normalization outside the addition, as in the original transformer. Repeat that zero branch experiment.

The result is the normalized input. That distinction carries into the derivative. With normalization inside the branch, the derivative contains a direct identity term. With normalization after the addition, even the shortcut passes through the derivative of normalization.

Xiong and colleagues studied gradient sizes at initialization and tested learning rate warmup under these arrangements. Their analysis helps explain why placement can affect stability. It doesn't tell us to delete warmup from every training recipe. Some architectures even normalize both the input and the branch output.

## 06:52 10 · What does an activation buy us?

$$
W_2(W_1x)=(W_2W_1)x
$$

Imagine removing the rectifier from our network. Two linear maps in succession collapse into one matrix product. Even a gigantic intermediate dimension won't change that fact. Adding biases gives an affine map, which still can't change its slope across different inputs.

The rectifier gives different regions different slopes. In one dimension any negative input becomes zero. A smooth alternative called GELU multiplies the input by the standard normal cumulative probability at that point. Small negative inputs can have a small negative output.

Another option multiplies the input by its sigmoid. That's the activation often called swish, with the scale fixed to one. At zero the output is zero. At a large positive input the gate approaches one. Now we'll use this smooth function to control another learned feature.

## 07:53 11 · A gate on a second path

$$
{\rm SwiGLU}(x)=W_d\big({\rm SiLU}(W_gx)\odot W_ux\big)
$$

Send the same normalized vector through two different matrices. Apply swish to one result. Multiply corresponding entries from the two results. Finally, use a third matrix to project back to the model width. That's the gated feed forward layer shown here.

Suppose one gate input is zero while the other branch supplies seven. The product is zero. Change the gate input to two. Its sigmoid is about point eight eight, so the activated gate becomes about one point seven six.

Multiply by seven. The feature has grown to about twelve point three. Calling this a gate can be misleading if it makes you picture a probability between zero and one. The activated multiplier can amplify a value or even change its sign.

## 08:47 12 · Make the comparison fair

$$
2d(4d)=3dh\quad\Longrightarrow\quad h=8d/3
$$

Count the weights in an ordinary feed forward network. We expand from width d to four times d, then project back. Ignoring biases, that's eight times d squared. A gated network at that same hidden width has an extra input matrix.

Equate the budgets and solve for the gated width. We get eight thirds of the model width. For a model width of seven hundred sixty eight, that gives two thousand forty eight hidden units instead of three thousand seventy two. Both versions now use the same number of matrix entries.

In the paper on gated linear unit variants, Shazeer found gains for some gated choices in transformer experiments. To test that idea yourself, compare at a fixed budget, repeat across seeds, and time the actual implementation. Equal parameter counts needn't imply equal wall clock time.

## 09:46 13 · Serial or parallel branches?

$$
y=x+A(N_1(x))+F(N_2(x))
$$

In our original trace, the second branch read four and five because attention had already written its message. What if both branches started together? The feed forward network would have to read three and four instead. It couldn't wait for the update.

Normalize three and four and run our little network again. The new update is roughly point eight five and point two eight. Add the original attention message too. We end near four point eight five and five point two eight. Compare that with the serial answer.

So the ability to run branches in parallel comes from changing which inputs they consume. The change affects the function we're training. Next time we'll put these choices together and design a model under a fixed parameter budget, then look for warning signs during training.

