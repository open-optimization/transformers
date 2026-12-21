# 3.3 · How word order enters attention

[Notebook](Lab.ipynb) · [Python](Lab.py) · [Scene transcript](Transcript.md) · [Interactive exercise](Explorer.html)

## A signed rotary test

The signed displacement here is key position minus query position. The cosine term alone cannot distinguish direction. A nonzero sine coefficient exposes sign errors. In cached inference, accidentally using a fresh position zero breaks the identity even though every rotated vector still passes a norm check.

**Try it.** Which displacement makes both teaching clocks return to their beginning for the first time after zero?

<details><summary>Worked answer</summary>

The fast period is 12 and the slow period is 72. Their least common multiple is 72. This exact coincidence need not occur with practical frequencies expressed in radians.

</details>

## 00:00 01 · A swap that changes everything

$$
\text{dogs chase cats}\quad\ne\quad\text{cats chase dogs}
$$

Dogs chase cats. Cats chase dogs. If you're the cat, the order of those words matters quite a bit.

Let's put a period at the end of each sentence, and ask what the period can read in the very first attention layer.

It can see every word before it. But suppose we give the layer only word identities, with no position information.

Here's the surprise. Even with lots of heads, the period gets exactly the same message in both sentences. Let's see why.

## 00:39 02 · What survives a shuffle?

$$
\sum_i w_{\pi(i)}v_{\pi(i)}=\sum_i w_i v_i
$$

Picture four cards, including the period. Our final query gives dogs half the weight, chase a quarter, cats a fifth, and the period the last five percent.

For easy arithmetic, use a value of two for dogs, minus one for cats, and zero for the others. The answer is one minus point two.

Now swap the nouns. The keys move with the words, so the weights move too. And each weight still multiplies the very same value.

We're just adding the same terms in a different order. That argument is for this last row in layer one. Earlier rows have different causal prefixes. Later layers can use that difference.

## 01:23 03 · Put position into an angle

$$
q_3=R(3\theta)q
$$

One way to break the tie is called rotary position embedding, or rope. Instead of writing a position number on each value, we'll turn the queries and keys.

Draw a key as an arrow pointing right. Pick a turn of thirty degrees per step. That's a teaching example, so we can do the math by eye.

At position zero, leave the arrow alone. At position one, turn it thirty degrees. At position two, turn it sixty.

Apply the same rule to the query at the period. It's at position three, so an arrow that started out pointing right now points straight up.

## 02:02 04 · The angle between them

$$
q_3^\top k_2=\cos(30^\circ)=\sqrt{3}/2
$$

Let's give dogs that right pointing key, and the period that right pointing query. We'll look at the raw dot product, before scaling or softmax.

With dogs first, its arrow stays horizontal. The query points up. Those two unit arrows make a right angle, so their dot product is zero.

Now put dogs at position two. The key turns sixty degrees. It's only thirty degrees away from the query.

The dot product jumps to the cosine of thirty degrees. That's about point eight seven. Moving the word has changed its score, even though its original key stayed the same.

## 02:42 05 · Slide the sentence over

$$
(n+s)-(m+s)=n-m
$$

Now for my favorite part. Slide both arrows forward one position. The key turns from sixty degrees to ninety. The query turns from ninety to a hundred and twenty.

They still have thirty degrees between them. So that dot product stays right where it was.

Try moving both again. Same result. What matters here is how far apart the positions are, along with the original directions and lengths.

That doesn't promise the whole model ignores a new prefix. Adding words could change the softmax denominator. We're holding the original query and key fixed.

## 03:24 06 · Why the rotations cancel

$$
q^\top R((n-m)\theta)k
$$

Let's write that in matrix form. Call the query position m, and the key position n. Each step turns an arrow by the angle theta.

Take the dot product of the two rotated vectors. Transposing the first product puts the query on the left, followed by the transpose of its rotation.

For a rotation, the transpose turns backwards. So we undo m steps, and take n steps forward.

That's n minus m steps. Shift both positions by a thousand, and the thousand cancels. This is where relative position enters the score.

## 04:04 07 · More than one clock

$$
s=\sum_j q_j^\top R((n-m)\theta_j)k_j
$$

A real head has room for many pairs of coordinates. Each pair can turn at a different rate. Imagine a fast hand and a slow hand.

With our thirty degree step, twelve steps bring the fast hand all the way around. That pair alone can't distinguish twelve steps from zero.

A second pair turning five degrees per step has only moved sixty degrees by then. Adding the contributions gives the head more information about distance.

These clocks give us a rule for relative position. What alternatives could we have chosen, and how do we test our implementation?

## 04:44 08 · Why not add a position vector?

$$
x_t=e_{\rm token}+p_t
$$

Before we turn those clocks into code, let's consider a simpler alternative. Keep a table with one trainable row for each position. Add the row for position zero to the first word. Add the row for position two to the third word.

Now the word dogs enters the first projection with different features depending on where it appears. The table can learn a useful pattern from data. But what happens when we ask for an entry beyond the last row we allocated?

With two thousand forty eight rows indexed from zero, that next position has no entry. We can extend or interpolate the table, but those are additional choices. Even rows near the end may be poorly trained if most examples were short. Check the distribution of training lengths.

## 05:38 09 · A clock added to the input

$$
p_t=(\sin(t\omega),\cos(t\omega))
$$

The original transformer offered another option. Generate sine and cosine features at several frequencies, then add those features to the token vector. There's no learned entry to look up, and you can evaluate the functions at positions outside the training range.

To see why pairs are convenient, think about moving forward by a fixed offset. The angle addition identities express the new sine and cosine as a linear combination of the old pair. The coefficients depend on the offset and frequency, not the starting position.

Both methods use angles, but where they enter matters. Adding features before projection permits interactions between content and position. Rotary embeddings transform the projected query and key directly. That's why we could prove a relative angle identity for their dot product without assuming a particular learned projection.

## 06:40 10 · A mistake cosine can hide

$$
q^\top R(t)k=(ac+bd)\cos t+(bc-ad)\sin t
$$

Our first example used two arrows pointing the same way. That's a dangerous choice for testing an implementation. The cosine of a negative angle equals the cosine of the positive angle. A reversed rotation could pass every one of those tests.

Turn the original key upwards. Keep the query pointing right. With a relative rotation of negative thirty degrees, the key now points sixty degrees above horizontal. Its horizontal component is positive one half. Try reversing that relative angle.

Now the horizontal component is negative one half. Expanding the two by two product explains why. The coefficient of the sine term can be nonzero when the original arrows point in different directions. This single asymmetric test can reveal a sign error the whole previous example missed.

## 07:38 11 · Put the pairs in memory

$$
\theta_j=B^{-2j/d},\quad j=0,\ldots,d/2-1
$$

Let's implement a common rotary schedule. Take an eight feature head and pair neighboring entries. A base of ten thousand gives four frequencies. Start at one radian per step and divide by ten each time in this eight dimensional example.

Multiply the position column by that row of frequencies. Each entry in the resulting table is an angle. Compute its sine and cosine once and reuse them across heads with the same schedule. Keep radians and degrees straight. Our thirty degree classroom example used different units.

Slice out the even and odd coordinates, compute both new components from the original pair, then interleave them again. Some implementations pair opposite halves instead. Both layouts can work with consistent projections. Switching layout under an existing checkpoint without adjusting the weights changes the calculation.

## 08:39 12 · A test for a cache bug

$$
s_{mn}=q_m^\top k_n/\sqrt d
$$

Suppose we processed three tokens together and stored their rotated keys. Now we generate one more token. The new input tensor has length one. If the position generator always starts at zero, which angle does the new query receive?

It receives the angle for the first position, even though it belongs at position three. The cache contains keys in the old coordinate system. Resetting just the new query and key changes the score against every earlier position in general.

Run the same four tokens in two ways. First compute the whole score matrix at once. Then rotate each arriving key with its correct absolute index and reuse it. Compare the last row before softmax. Looking there isolates the position calculation from value mixing and output projection.

## 09:37 13 · Longer is a testable claim

$$
R(t)^\top R(t)=I
$$

The rotation code in the lab has three checks. Squared length before and after must agree within rounding. The perpendicular arrows must give the signed answer we derived. And the last cached row must match the calculation on the complete sequence.

Those are correctness tests. To evaluate a model at long context, create a separate retrieval task. Put a made up train number near the beginning, middle or end of a document. Add similar looking distractors. Ask for the number and compare success across distances.

Being able to evaluate a sine at a million positions tells us nothing by itself about retrieval accuracy at that distance. Record the training length and test each range separately. We've now built an order sensitive message. Next we'll follow that message through both branches of a transformer block.

