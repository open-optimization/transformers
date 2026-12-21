# 3.2 · Multiple heads and the cost of context

[Notebook](Lab.ipynb) · [Python](Lab.py) · [Scene transcript](Transcript.md) · [Interactive exercise](Explorer.html)

## Cache cost versus sharing

The model has eight key and value heads, a width of 128 per head, a two-byte format, a 4096-token history and 1024-token local windows. Each local layer saves 12 MiB relative to a full grouped layer. This assumes physical eviction. Merely masking old entries in a full allocation does not save those bytes.

**Try it.** How many local layers reduce the grouped cache to at most 256 MiB?

<details><summary>Worked answer</summary>

Solve 512−12L ≤ 256. At least 22 local layers are needed. At 21 the cache still occupies 260 MiB.

</details>

## 00:00 01 · Two clues in one sentence

$$
h_1,\ h_2
$$

The seal swam upstream. Now, imagine we're reading that last word. What moved? And how did it move?

Seal gives us the animal. Swam gives us the action. We'd like to keep both clues, and still know which is which.

Last time, we made one weighted average. Today we'll let the same position make two different averages, side by side.

By the end, we'll see why simply making one average twice as wide doesn't give us the same freedom.

## 00:40 02 · One set of weights

$$
w_1+w_2+w_3=1,\qquad w_i\geq0
$$

Let's give each of our last three words a little card with two numbers. We'll leave out the article, and use numbers we've chosen by hand.

Seal carries a one in the first slot. Swam carries a one in the second. Upstream carries two zeros.

Suppose the weights are forty percent, forty percent, and twenty percent. Our message is point four, point four.

Can we get point eight in both slots? Take a second. How much total weight would we have to spend?

## 01:14 03 · A budget for each head

$$
[h_1\;h_2]=[0.8\;\;0.8]
$$

We'd need a hundred and sixty percent. A single row of attention weights only has a hundred percent to spend. So here's what we'll change.

Give the first head just the first column of our cards. Put eighty percent on seal, and ten percent on each remaining word.

Let the second head read the other column. This time, give swam eighty percent. Each head stays within its own budget.

Put the two answers next to each other. Point eight, point eight. Same two output slots. Two different ways of reading the sentence.

## 01:51 04 · Where the weights come from

$$
\operatorname{softmax}(0,\ln8,0)=\tfrac1{10}(1,8,1)
$$

So far, we've been handing out percentages. Let's make those exact weights with a dot product. We'll use just one number per query and key.

At upstream, let the first query be one. Give seal a key equal to the natural log of eight. The other two keys are zero.

The head width is one, so scaling changes nothing. Exponentiate, and we get eight, one, one. Divide by ten. There's our eighty percent.

The other head uses its own key projection. Put that log of eight on swam instead. Now the second calculation works exactly the same way.

## 02:31 05 · Learning the two views

$$
K_h=XW_h^K,\qquad V_h=XW_h^V
$$

Here's a way to build those projections. Start with the two numbers on a card. For the first key, multiply the first number by the natural log of eight.

For the second key, do the same with the second number. For the queries, we can add a constant feature of one and read that feature in both heads.

These are tiny examples of learned linear maps. In a real model, training adjusts the maps. Nobody has to label a head as the animal finder.

And our budget argument was for those fixed cards. If you let a single head learn new values too, it might solve this particular task another way.

## 03:15 06 · Putting the pieces together

$$
[0.8\;\;0.5]\begin{bmatrix}1&1\\1&-1\end{bmatrix}=[1.3\;\;0.3]
$$

We still have two numbers sitting side by side. That's concatenation. The output projection can now combine them in ways an average can't.

Let's make the first output their sum, and the second their difference. We get one point six and zero.

Now weaken the second head. Let it give swam just half the weight. The pair becomes point eight, point five.

Run the same projection. One point three, point three. The first number measures total signal. The second tells us which signal was stronger.

## 03:53 07 · Check the dimensions

$$
[H_1\; H_2]W^O\in\mathbb R^{3\times8}
$$

Let's scale up. Imagine three tokens with eight features each. We'll use two heads, each four features wide.

Each head builds a three by three table of scores. With a causal mask, each position can read itself and earlier words. Both heads follow that rule.

Each table mixes three rows of values into three rows of four numbers. Join the columns, and we're back to three rows of eight. The output projection keeps that width.

And now consider the cost of remembering all the keys and values when we generate a long answer.

## 04:32 08 · What can a decoder keep?

$$
K_{\rm old},V_{\rm old}\quad\longrightarrow\quad [K_{\rm old};k_t],[V_{\rm old};v_t]
$$

Picture a decoder that just read the seal swam. It predicts upstream. For the next prediction it could run all four words through the whole network again. But which of the previous representations could possibly have changed when we added that last word?

In a causal decoder at evaluation time, with positions fixed and no other path to the future, the first three rows couldn't read the new token. Their keys and values in each layer remain usable. Store them instead of rebuilding them on every call.

Compute the new query, key and value. Append the key and value to the cache. Compare the new query with all the available keys, including the one just appended. We still have to read the past. What we've saved is the work of computing those past projections again.

## 05:30 09 · Price the cache

$$
M=2LBTHr\,s
$$

Let's see what that convenience costs. Count two arrays, one for keys and one for values. Each layer stores a row for every token in every sequence, for every key and value head. Multiply by the width of a head and the bytes per number.

Take one sequence of four thousand ninety six tokens, thirty two layers, thirty two heads and a hundred twenty eight features per head. With two byte entries, a single layer already takes sixty four binary megabytes for these two arrays.

Multiply by thirty two layers. We've used two binary gigabytes even before counting model weights. Eight independent sequences at that same length would need sixteen. If your service slows down as prompts get longer, watch the volume of cached data passing through memory.

## 06:26 10 · Share the library of keys

$$
H_q=32,\quad H_{kv}\in\{32,8,1\}
$$

Standard multi head attention lets every query head have a separate set of keys and values. But a query can still ask a different question while searching the same set of keys. That's the idea behind grouping. Keep the number of query heads fixed.

Divide thirty two queries into eight groups of four. Each group now uses just one key projection and one value projection. We've divided storage by four. What happens if all thirty two query heads share a single pair of projections?

That's multi query attention. The cache drops to sixty four binary megabytes across the entire stack. Each query still computes its own softmax. The storage reduction is real, but a naive implementation that physically copies the shared keys can squander much of the benefit.

## 07:25 11 · A controlled comparison

$$
a^{(h)}=\operatorname{softmax}(K_{g(h)}q_h/\sqrt r)
$$

Try two keys, zero and one, with scalar queries. Give the first query a positive value equal to the natural log of three. The second key gets three quarters of the weight. Now change only the query by reversing its sign.

The first score stays zero and the second becomes negative. Its exponential is one third. After normalization the second key gets only one quarter. We have two different attention distributions even though both heads used exactly the same keys.

Sharing imposes a constraint on what can be stored. Whether it costs predictive quality depends on the trained model. The grouped query study by Ainslie and colleagues examined adapting existing models with additional training. Its speed and quality measurements depend on that setup. A cache formula alone can't predict accuracy.

## 08:25 12 · Another lever is distance

$$
{\cal J}_t=\{\max(0,t-w+1),\ldots,t\}
$$

Instead of changing the number of heads, limit the positions available to each query. With a window of three including the current token, position six reads four, five and six. Could a signal from position two still influence it after two layers?

Yes. At the first layer, position four can read two. At the second layer, position six can read that updated position four. Every additional layer extends the possible reach by two positions in this example. Reachability doesn't guarantee the model preserved the useful information.

A stack of local layers can pass information in stages. Interleaving some full attention layers provides direct routes to distant positions. The full layers still need their longer histories. Count each type separately before estimating how much cache you can remove.

## 09:27 13 · Measure the right savings

$$
M\propto H_{kv}\sum_{\ell=1}^{L}T_\ell
$$

Here's one final design exercise. Use eight key and value heads throughout. Of thirty two layers, let twenty four keep a thousand twenty four positions and eight keep all four thousand ninety six. Assume the local implementation actually discards older entries.

Each full layer takes sixteen binary megabytes. A local layer takes four. Multiply by the counts and add the results. You should get two hundred twenty four binary megabytes, compared with five hundred twelve for an entirely full grouped model.

In the lab, change the window and the group count separately. Test a cached calculation against an uncached one with the same mask. Then measure latency. We've accounted for the cost of keeping the words. Next we'll ask how the model remembers which order they came in.

