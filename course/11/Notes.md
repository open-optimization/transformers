# 1.1 · What does a language model learn?

[Notebook](Lab.ipynb) · [Python](Lab.py) · [Scene transcript](Transcript.md) · [Interactive exercise](Explorer.html)

## Observe more rare endings

An extra observation changes both the numerator and the denominator. Adding one to each of four counts is equivalent to mixing the empirical forecast with a uniform distribution, giving the uniform part weight 4/(N+4). For ten observations that is almost 29 percent. As the sample grows the influence of that prior shrinks.

**Try it.** If a fourth class never occurs, how many observations make its smoothed probability exactly 1 percent?

<details><summary>Worked answer</summary>

Solve 1/(N+4)=0.01. The answer is 96. With 96 observations of the other outcomes, the denominator after smoothing is 100.

</details>

## 00:00 01 · One word left blank

$$
P(\text{late}\mid\text{the train is})
$$

Imagine you're writing the announcements for a railway station. Every message starts the same way. The train is... Now, before you finish that sentence, I want you to do something a little stranger. Put a price on each possible ending.

You can spend a total of one dollar. Put more money on the endings you think are more likely. If the word you backed gets announced, we'll look at how much money you put on it.

That's the first distinction we'll need to build a language model. A guess names one ending. A distribution tells us something useful about every ending, including the ones we'd never pick first. How should we score that distribution?

## 00:49 02 · A model small enough to inspect

$$
p_i=c_i/\sum_j c_j
$$

Our entire training set is ten announcements. Six say late, three say early, one says here. For this first experiment, those are the only possible endings, and each ending gets its own token.

Let's try a rule. Count each ending and divide by ten. You could implement that with a dictionary. If tomorrow is anything like today, this gives us a place to start. But why choose exactly those fractions?

Suppose we only care whether our first choice matches. Predict late every time and we get six out of ten. Claim we're absolutely certain, or just barely favor late, and our accuracy won't change. We'd like to tell those forecasts apart.

## 01:38 03 · How expensive is a surprise?

$$
\ell(p,y)=-\log p_y
$$

We'll charge a penalty called log loss. Find the probability assigned to the word that actually occurred, take its natural logarithm, and flip the sign. For late, that's a little over half a unit. Smaller penalties are better.

Now the announcer says here. We'd assigned that word one tenth. Our bill jumps to about two point three. What would happen if we'd put everything on late? Think about what the logarithm does as its argument approaches zero.

Every time we divide the probability by ten, the bill increases by the same amount. Assigning exactly zero to a word that occurs gives infinite loss. That's a strong reason to keep some probability available for surprises.

## 02:26 04 · Why use the observed fractions?

$$
L=-\sum_i f_i\log p_i
$$

Take our ten announcements and average the bills. Rather than adding ten numbers separately, collect the identical terms. Sixty percent of the time we pay for late. Thirty percent for early. Ten percent for here.

If we split the money equally, every bill is the natural log of three. That's about one point one. Our frequency table brings the average down to about point nine. Could we do even better on these ten observations?

Imagine moving a penny from late to early. The slope of each loss term depends on frequency divided by assigned probability. At our proposed answer all those ratios equal one. To first order the gains and losses cancel. Convexity makes this a minimum.

## 03:19 05 · A sentence is a sequence of bets

$$
P(a,b,c)=P(a)P(b\mid a)P(c\mid a,b)
$$

So far we gave the model most of the sentence for free. A language model also has to handle shorter beginnings. What comes after the? What comes after the train? Each question gets its own distribution.

Given the first word, suppose the next three correct choices receive probabilities one half, two fifths, and three fifths. Multiply them. We get twelve percent for that continuation. No independence assumption is hiding in this calculation.

Each probability already conditions on what we've read. That's the chain rule. Taking logarithms turns the product into a sum, which lets us train on individual positions while scoring an entire sequence. Long products also become much easier to represent numerically.

## 04:12 06 · Training in parallel

$$
x_{1:T-1}\longrightarrow x_{2:T}
$$

Let's lay the sentence on two strips. On the top strip, write all but the last word. Underneath it, write all but the first. Each column now contains a current word and the target immediately to its right.

Here's the temptation. The answer to the first question is sitting right there on the top strip, one space ahead. If the model looks over to the right, it can get a perfect score without learning how to predict anything.

A causal mask restricts which positions can exchange information. The training computer knows the whole sentence, so it can work on all three positions together. When we generate new text, the continuation doesn't exist yet. That difference changes how fast we can work.

## 05:01 07 · When counts run out

$$
z=Wh+b,\qquad p_i=e^{z_i}/\sum_j e^{z_j}
$$

A new announcement arrives. The ferry is... Our table has never seen a ferry. We could fall back to the last word alone, but now the ferry is and the coffee is would have exactly the same forecasts.

A neural model learns vectors for tokens and combines information from the prefix into a state. Similar situations can produce similar states. Sharing parameters this way gives us a chance to transfer what we learned about trains to ferries.

A final linear map turns the state into one score per vocabulary entry. Exponentiate each score and divide by the total. For instance, scores equal to the logarithms of six, three and one reproduce our table exactly. Training changes the scores indirectly by changing the parameters.

## 05:55 08 · Generation is a separate decision

$$
p_i(T)\propto e^{z_i/T}
$$

The model is ready. Should every announcement say late? Choosing the largest probability would do exactly that in our experiment. Sampling gives different answers across repeated trials. Neither procedure checks what happened at the station.

A temperature setting changes the distribution before sampling. At one, keep our original odds. At one half, we double the scores. Since those scores are logarithms of counts, doubling them squares the counts after exponentiation.

Now we have forty six parts. Late gets thirty six of them, about seventy eight percent. We made the output more predictable without learning a single new fact. A confident answer about the train still needs a reliable source of current information.

## 06:47 09 · An honest test

$$
{\rm PPL}=\exp(L)
$$

Before fitting anything, reserve some announcements for later. If our goal is forecasting tomorrow, a chronological split might make more sense than randomly mixing announcements from the same day. Use validation for decisions. Keep a final test separate.

Try this small test yourself. We observe late, here, early, once each. Will our trained table beat the uniform forecast on average? Think about the ten percent assigned to here before you decide.

This time the uniform forecast wins. Multiply point six, point one and point three, take the negative log and divide by three. Exponentiating the result gives perplexity, about three point eight. Compare perplexities only when the prediction units and evaluation text match.

## 07:40 10 · What to build first

$$
{\tt loss}=-{\tt mean}(\log p[{\tt targets}])
$$

In the lab, start with three counts in a NumPy array. Divide by their sum, index the result with the three observed labels, then average the negative logs. You should recover the test loss we just computed.

Now replace one occurrence of late with here in the training set. Before running the cell, predict which held out bills will change. Here becomes cheaper, late becomes more expensive, and the price of early stays exactly the same.

We've built a small version of the loop we'll keep using. Choose what counts as an example, fit a distribution, then decide how to use it. Next we'll look inside that first choice. What happens when the training set contains the same announcement a thousand times?

## 08:31 11 · A model you can fit by hand

$$
p_i=\frac{c_i+1}{N+K}
$$

Before we leave the station, let's fix one flaw in our code. Add a fourth possible ending, cancelled. We have no examples of cancellations, even though we know they can happen. Our maximum likelihood solution gives that outcome zero probability.

Try giving every ending one imaginary observation. Now we've got seven, four, two and one. Their sum is fourteen. Even a cancellation gets one fourteenth. We've paid for that protection by taking a little probability away from the common ending.

That's called add one smoothing. It's easy to code and worth testing. Imagine applying it with a vocabulary of fifty thousand tokens and only ten observations. The imaginary examples would overwhelm our actual data. A useful trick in a tiny table can be a terrible default at scale.

## 09:30 12 · How to compare two runs

$$
\Delta L=L_{\rm new}-L_{\rm old}
$$

If you try smoothing in the lab, keep the list of allowed endings fixed across both runs. Otherwise, changing the list and changing the rule at the same time makes it hard to say which change helped.

Put one cancellation into the test set. The original model fails immediately. Remove it, then repeat the comparison. You may see a much smaller difference. That dependence on a handful of examples should make us careful about grand conclusions from this experiment.

In your notebook, record the counts, the rule, and the test sentences alongside your two numbers. Now another person can reproduce the comparison. That habit is going to matter just as much when our table turns into millions of learned weights.

