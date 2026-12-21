# 1.2 · From raw text to an assistant

[Notebook](Lab.ipynb) · [Python](Lab.py) · [Scene transcript](Transcript.md) · [Interactive exercise](Explorer.html)

## Duplication changes the objective

Deduplicating by text alone would collapse six independent late events into one. The lab separates an event identifier from a category label. A group split protects against reprints of the same event appearing on both sides, but independent events may still share text. Which split is appropriate depends on what you hope to predict.

**Try it.** How many extra delay reports raise the page estimate to at least 90 percent?

<details><summary>Worked answer</summary>

Rearranging (6+x)/(10+x) ≥ 0.9 gives 0.1x ≥ 3. Thirty duplicated reports are enough, even though the actual trains have not changed.

</details>

## 00:00 01 · One sentence, many copies

$$
p_{\rm late}=6/10
$$

Imagine the train station posts its ten announcements online. One particularly bad delay makes the news. Nine other sites copy that announcement word for word. We download every page and train on everything. What has the model just learned?

The fraction of late trains in our text jumps from sixty percent to nearly seventy nine percent. The timetable didn't change. We measured how often someone printed a sentence, and confused that with how often an event happened.

This distinction runs all the way through training. We'll follow one announcement from the web into a model, then turn the model into an assistant. At each step we'll ask what observation is actually being rewarded.

## 01:02 02 · Reading a page

$$
19\ {\rm pages}\longrightarrow 10\ {\rm distinct\ messages}
$$

Open a railway website as plain text. At the top are navigation links, then a delay notice, then a long footer listing every station. If you keep the whole page, which words will occur most often across the site?

A text extractor tries to keep the meaningful content. Keep enough metadata to trace it back to the source. Otherwise, when a strange phrase starts appearing in generations, you'll have no way to discover it came from the same footer on a million pages.

Extraction is only one decision. We also need appropriate usage rights, privacy checks, language identification and quality filters. Inspect examples that failed each filter. A rule against short documents might discard almost every useful announcement in this particular collection.

## 02:06 03 · When should two records count once?

$$
J(A,B)=\frac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}
$$

For exact copies, group identical text and keep one representative. Comparing addresses alone would miss the copies. Comparing raw pages would miss versions with different advertisements. The order of our cleaning steps already changes what survives.

What about almost identical text? Consider the sets of words in these two messages. Train and today are shared. Across the pair there are four distinct words. The size of the intersection divided by the size of the union is one half.

That's Jaccard similarity. Longer phrases or shingles can capture word order. But even a single changed word could reverse the meaning. Set a threshold by reviewing candidate pairs. Keep genuine repeated events if event frequency is what you want to estimate.

## 03:09 04 · A test the model has seen

$$
D_{\rm train}\cap D_{\rm test}=\varnothing
$$

Suppose we randomly split the nineteen pages into training and test files. A notice can now appear on both sides. An excellent test score might mean the model recognizes yesterday's copied announcement. We wanted to know whether it could handle a new one.

One solution is to cluster related documents first and give each cluster a single destination. Check overlap after splitting. In forecasting, also respect the boundary in time. The training archive shouldn't include a later correction to an earlier delay.

Even a public benchmark can leak into a web crawl through worked solutions. An exact match scan is a useful first check. Paraphrases can still get through. Record what you checked so readers know how much confidence to place in the score.

## 04:10 05 · Pretraining

$$
L=-\frac1T\sum_{t=1}^T\log p(x_t\mid x_{<t})
$$

Once we've selected the text, a tokenizer maps it to integers. Group the integers into windows, and pair each position with the next token. The text itself provides the labels. We don't need a person to annotate every prediction.

For each target we charge the negative log of its probability. Average across the positions that count. Backpropagation tells us how a small change to each parameter would affect that loss. An optimizer uses that information to choose an update.

Which updates happen most often depends on the mixture. Imagine drawing half our windows from manuals even though manuals make up only one percent of the archive. That sampling choice gives instructions much more influence than a uniform draw from the archive would.

## 05:11 06 · Spending the compute budget

$$
C\approx 6ND
$$

Now suppose we can afford a fixed number of arithmetic operations. We could train a small model on more tokens, or a larger model on fewer. As a first approximation for a dense transformer, training work scales with the product of these two quantities.

Take a million active matrix parameters and ten million training tokens. Multiply the two numbers, then multiply by six for a rough forward and backward estimate. That's sixty trillion floating point operations. We'll derive that factor in the systems unit.

Double the model size at the same budget. How many tokens can we afford now? About five million. Whether that trade improves the result is an empirical question. Attention at long context can also make the simple estimate badly underestimate the bill.

## 06:15 07 · Scale is an experiment

$$
L(C)=L_\infty+aC^{-\alpha}
$$

Run a family of inexpensive experiments first. Use the same validation set. At each budget compare a few model sizes and record the best validation loss. A fitted scaling curve can help decide where the next experiment is most valuable.

In this example the loss approaches a floor. If the exponent were one half, multiplying compute by four would halve the gap to that floor. It wouldn't cut the entire loss in half. The gap is the quantity to watch.

Try holding the largest run out of the fit and predicting it. If the prediction fails nearby, extrapolating a hundred times farther is a gamble. Hardware matters too. Two runs with the same theoretical work can finish hours apart if one spends most of its time moving data.

## 07:16 08 · Teaching the response format

$$
L_{\rm reply}=-\sum_t m_t\log p_t
$$

A pretrained model might continue a question by printing another question from a frequently asked questions page. We'd like a direct answer. For supervised fine tuning, we collect demonstrations of the kind of reply we want.

Here's a good response when the train number is missing. Ask for it. Mark the user and assistant turns with explicit delimiters. During training the model can read the question while we give loss only to the response tokens in this example.

That's the job of this mask. A zero removes a target from the bill. It doesn't hide the prompt from attention. Include an end marker among the supervised targets so that stopping at the right time is one of the behaviors being taught.

## 08:13 09 · Learning from a preference

$$
P(A\succ B)=\frac{1}{1+e^{-(r_A-r_B)}}
$$

Sometimes it's easier to compare answers than write one. Show a reviewer two responses to the same question. One asks for the missing train number. The other confidently invents a departure time. Record which reply the reviewer prefers.

One approach fits a reward model. A zero difference in scores predicts a tie in preference probability. Give the preferred answer a score advantage equal to the natural log of three, and its predicted chance of winning becomes seventy five percent.

A separate optimization step can favor responses with higher predicted reward while penalizing drift from a reference model. Another family of methods trains directly on pairs. Neither method automatically guarantees truth. A reviewer who favors confident prose can teach the wrong lesson.

## 09:18 10 · Give the assistant a test

$$
{\rm accuracy}=\frac{\rm correct}{\rm tested}
$$

Write three kinds of tests. When we supply a verified timetable, the model should read it. When the train number is missing, it should ask. When it has no live data, it should say what it cannot verify.

Suppose the results are eight, two and nine successes out of ten in those categories. What would you fix first? A single overall score hides the recurring failure to ask a question when the identifier is missing.

Inspect those errors, improve the examples, then use fresh tests. Keep the original breakdown for comparison. We've followed text all the way to behavior. In the next lesson we'll slow down at a step we skipped. What exactly happens when a computer reads a single accented letter?

