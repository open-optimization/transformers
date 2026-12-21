# 1.4 · Train a tokenizer by hand

[Notebook](Lab.ipynb) · [Python](Lab.py) · [Scene transcript](Transcript.md) · [Interactive exercise](Explorer.html)

## Replay a frozen vocabulary

The objective here is a greedy reduction in positions. It is not the language model loss. In particular, the model may find a frequent composite token difficult to predict. Freeze merge order before evaluation and report token counts on a separate corpus. A decoder needs only bytes per ID, while the encoder needs the priorities as well.

**Try it.** What happens if you stop after two rules and encode train?

<details><summary>Worked answer</summary>

The result is [116,257,110]. The middle token is rai. Applying the last rule combines that token with the final n, leaving two tokens.

</details>

## 00:00 01 · A dictionary with three empty slots

$$
256+3=259
$$

Suppose you're allowed three shortcuts on your keyboard. You type rain three times, rail twice, and in once. What would you put on those three keys? You could spend a shortcut on a whole word. Our algorithm has a more interesting constraint.

Each new shortcut must join exactly two existing symbols. Once you've made a shortcut, you can reuse it inside another one. We'll start with all two hundred and fifty six possible bytes and build three additional entries.

We'll do the training by hand, then use the frozen rules to encode a word we never saw. Keep those stages separate. Training chooses a dictionary. Encoding a new message should never silently change that dictionary.

## 00:58 02 · Where can a merge happen?

$$
3(4)+2(4)+2=22
$$

Write each word as separate letters. These particular letters happen to occupy one byte each. Count all the positions, including repeated words. Three copies of four, two copies of four and one copy of two give twenty two.

We're treating each example as an independent string. There are no spaces to encode between examples. We've decided that a pair can never jump across a boundary. Real tokenizers often split a document into pieces before learning merges.

A pretokenizer might attach a space to the word that follows, or split digits away from letters. Those rules change which patterns can ever become a single token. If exact decoding matters, make sure every original byte survives that split.

## 01:54 03 · Count every neighbor

$$
c(a,b)=\sum_w f_w\,n_w(a,b)
$$

Slide a small window across rain. The first pair appears in each of the three copies. Before you write down three, check rail. It begins the same way, so the total count is five.

Advance the window one place. The middle pair also appears five times. Overlap is legal while counting. We haven't replaced anything yet. We're simply asking how frequently each candidate occurs in the current collection.

The last pair in rain occurs three times there, plus once as a standalone word. The last pair of rail occurs twice. Now we've got a tie at the top. A tiny implementation choice is about to make a visible difference.

## 02:43 04 · A deterministic tie break

$$
22-5=17
$$

Choose the first winner encountered while scanning the examples in the order shown. That gives us the first two letters of rain. Another implementation might pick the alphabetically smaller pair. Both rules are defensible, but they produce different merge lists.

Store the concatenated bytes under a fresh integer. Our original identifiers run from zero through two hundred fifty five, so we can use two hundred fifty six. Replace every nonoverlapping occurrence in all six examples.

Five replacements each save one position. We're down to seventeen. Look closely at the other tied candidate. The letter a has been absorbed into the new token. Reusing the old counts would now select a pair that doesn't exist.

## 03:39 05 · Build a longer prefix

$$
17-5=12
$$

Count again. The two byte shortcut followed by the letter i appears in all five of the longer examples. The final pair of rain still appears four times in total. Which shortcut should we build next?

Five beats four. Join the existing shortcut and the next letter. The new entry represents three bytes even though the rule still joins just two symbols. This ability to build on previous work is what gives the method its range of token lengths.

Now each example takes two tokens. Six examples, twelve positions. Notice how the final pair of rain has disappeared as a separate opportunity inside that word. The standalone word in is still available. Count only the neighbors you see now.

## 04:35 06 · Spend the last slot

$$
12-3=9
$$

With one slot left, we could finish rain, finish rail, or merge the little word in. The three candidates have counts of three, two and one. Finishing rain gives the largest immediate saving. Give it identifier two hundred fifty eight.

Check the final length in two ways. Twelve minus three gives nine. Or add three single tokens for rain, four positions for the two copies of rail, and two for in. Both routes agree.

Divide twenty two by nine and you get about two point four four bytes per token. This is our training result. A railway archive and a collection of recipes could give very different results with exactly this dictionary.

## 05:27 07 · Encode something new

$$
{\tt train}\longrightarrow[116,258]
$$

Take the word train. No training example began with that first letter. Start with five bytes anyway, then replay our first rule. The first letter stays by itself while the next two collapse into our first shortcut.

Apply the second rule, then the third. The result is a plain letter followed by a complete token for rain. In decimal that's one hundred sixteen and two hundred fifty eight. The unknown word took just two positions.

To decode, look up the bytes for each identifier. Concatenate them, then decode the entire byte string as text. We never needed to guess where a word began. The merge list controlled encoding. The byte dictionary is enough to reverse it.

## 06:19 08 · When occurrences overlap

$$
{\tt aaaaa}\longrightarrow[{\tt aa},{\tt aa},{\tt a}]
$$

Here's a useful bug detector. Write the same letter five times. How many adjacent pairs do you count? There are four windows. Now ask how many pairs can actually be replaced in a single left to right pass.

Only two. Once we consume the first two letters, we can't use the second letter again. A successful replacement advances the cursor by two. On a miss we copy just one symbol and advance by one.

So the frequency of a candidate can overstate the immediate savings. Even without that complication, choosing the most frequent pair greedily doesn't search over every possible sequence of future merges. It's a practical procedure with a specific rule.

## 07:11 09 · Read the training loop

$$
{\rm cost\ of\ rescanning}=O(MN)
$$

In Python, pair each sequence with a version shifted by one. Zip stops at the shorter list. Feed those pairs to a counter. When a word appears many times, store it once with a frequency and multiply its contribution by that frequency.

Pick a winner, append its two identifiers to an ordered list and update each sequence. Stop when the vocabulary budget is filled or when no pair remains. Our reference implementation rescans everything so you can inspect each intermediate result.

With millions of words that repeated scan is expensive. Keep an index of which words contain each pair. After a merge, update counts for affected neighbors. Test the faster version against the simple one, including ties, repeated symbols and empty inputs.

## 08:12 10 · What needs to travel with a model?

$$
D(E(s))=s
$$

Imagine receiving a trained model and only the unordered set of token spellings. If two shortcuts compete for the same letter, which gets applied first? You need the ranks. You also need the mapping between each token and its embedding row.

Save the pretokenization rules and any reserved identifiers for document boundaries or message roles. Distinguish inserting a control token deliberately from reading literal text that happens to look like its name. Decide that policy before tokenizing user input.

For your final test, measure exact reconstruction, average length on unseen text, and processing time separately. Our next unit begins with the resulting integers. We'll arrange them in a tensor, then discover why rearranging a tensor sometimes costs no extra storage at all.

## 09:14 11 · An unseen word challenge

$$
{\tt railing}\rightarrow[257,108,105,110,103]
$$

Before you try the code, there's one last word I want you to predict. Railing. Write the seven letters separately. Apply only our three rules in the order we learned them. Which letters join together? Which tempting pair did we never actually add?

The first three letters form a single prefix. The remaining four stay separate. You might have wanted to combine the letters i and n near the end. That pair appeared in training, but it never won a slot. Seeing a pattern and learning a shortcut for it are different things.

Now turn those five numbers back into a word. An exact round trip is necessary, but it's also worth checking the precise identifiers. A program that simply returns every original byte would pass the round trip test without using a single merge. That's why our lab checks both.

