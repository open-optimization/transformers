# 1.3 · How computers read text

[Notebook](Lab.ipynb) · [Python](Lab.py) · [Scene transcript](Transcript.md) · [Interactive exercise](Explorer.html)

## Represent the same text differently

A grapheme cluster approximates what a reader experiences as a character. A code point is a Unicode value. A byte is a storage unit. These three segmentations answer different questions. The counts here assume concatenation with no separators. Normalization is a separate design decision from the choice of a reversible byte codec.

**Try it.** If the four precomposed code points are stored as four 32-bit integers, how many bytes does one order occupy?

<details><summary>Worked answer</summary>

Sixteen bytes, compared with five bytes for the UTF-8 text itself. Shorter token sequences can still cost more to store as raw IDs.

</details>

## 00:00 01 · How long is a coffee order?

$$
{\tt len}(s)\ne {\tt len}(s.{\tt encode}())
$$

Here's a quick bet. If I type the word café, including that accent, how many things do I send to a language model? The obvious answer is four. I'll show you how to get five, six, or even one without changing what you see.

Start with the word in a plain text file encoded in UTF-8. The first three letters each take one byte, but the last takes two. A model that reads one byte at a time would make five separate reads.

A different model could have the entire word in its vocabulary. To understand why that matters, we're going to write three little encoders. Our first test is simple. Can a stranger recover the original order exactly, including the spaces?

## 01:01 02 · Two functions and a promise

$$
D(E(s))=s
$$

Call the first function encode. It turns a string into a list of integer labels. Our second function, decode, accepts that list and returns a string. Anyone saving the labels needs the very same convention for looking them up later.

Consider a common shortcut in Python. Split on whitespace and join the pieces with a single space. Try a sentence with two spaces between the words. The two spaces have become one. What information would let us put the other one back?

If two different strings produce identical lists of integers, no decoder given just that list can always make the right choice. That's a mathematical obstacle. Try a tab and a newline in the lab. Both disappear with that shortcut.

## 02:02 03 · One number per code point

$$
{\tt ord}(\text{e})=101,\quad {\tt U{+}00E9}=233
$$

Our first reversible approach is to walk through the Python string one code point at a time. Unicode gives each of these a number. The lowercase letters at the start of our order have numbers ninety nine, ninety seven and a hundred and two.

The final code point has number two hundred thirty three. Map the numbers back with Python's character function and join the results with no separator. We've recovered café. Spaces have their own numbers, so multiple spaces are preserved.

Remember that these numbers are labels. Just because two labels are consecutive doesn't mean their meanings are similar. A model usually uses each label to look up a trainable vector. The distance between those vectors is a different question.

## 03:01 04 · An accent with two spellings

$$
{\tt U{+}00E9}\ \longleftrightarrow\ {\tt U{+}0065}\ {\tt U{+}0301}
$$

We wrote the last letter using one precomposed character. Another keyboard can produce a plain letter e followed by a combining accent. Your screen may display precisely the same shape. Your program now sees two code points at the end.

That makes five code points for the whole order. The separate accent takes two bytes, in addition to the plain letter. So this version consumes six bytes. Compare the strings directly in Python, and you can get false.

Unicode normalization can bring these particular spellings together. That's useful when comparing names. If we normalize before encoding, though, we can only promise to recover the normalized form. Decide whether your application needs exact recovery before applying that step.

## 04:02 05 · What does the table cost?

$$
{\rm entries}=Vd
$$

Let's price a hypothetical character table. Suppose we've selected a hundred thousand possible symbols, each with a vector of length seven hundred sixty eight. Count the numbers in that table. Each extra symbol adds another full row.

At two bytes per entry the table alone needs about a hundred and fifty four million bytes. That excludes gradients and optimizer state. If a symbol occurs only once in our data, how much evidence have we got for choosing all those entries?

We could shrink the table to just the characters in our training archive. But a traveler types a name in a script we never saw. Mapping every new character to the same unknown label loses information. We need a smaller alphabet with broader coverage.

## 05:03 06 · Eight bits at a time

$$
2^8=256
$$

A byte gives us exactly two hundred and fifty six possibilities. We can represent any valid Unicode text as a sequence of bytes using UTF-8. In Python, encode the string, then ask for a list of the resulting integers.

The last two entries for our first coffee order are a hundred ninety five and a hundred sixty nine. Together they represent the accented letter. Neither entry on its own is the Unicode number we used earlier. We've changed representation.

To reconstruct the order, make one byte string from all the integers. Only then decode it. A single byte token can end in the middle of a character. Decoding each token separately can produce an error even when the complete stream is perfectly valid.

## 06:04 07 · Follow the bits

$$
233=3\cdot64+41
$$

Let's actually unpack that letter. Divide two hundred thirty three by sixty four. The quotient is three and the remainder is forty one. Those six low bits will go in the second byte. The rest go in the first.

For a two byte sequence, the leading byte starts with the bits one, one, zero. The continuation starts with one, zero. Add the payloads to those prefixes and we get a hundred ninety five, then a hundred sixty nine.

Strip the prefixes and reverse the arithmetic. We get back two hundred thirty three. This explains why the first byte alone was incomplete. Its prefix explicitly tells the reader to expect a continuation. In a streaming interface, save that partial sequence.

## 07:02 08 · Counting what fits

$$
r=\frac{\text{input bytes}}{\text{tokens}}
$$

A small alphabet gives the model more positions to process. One way to quantify this trade is to divide the byte count of the original text by the number of tokens. With one token per byte, that ratio is exactly one for nonempty inputs.

For the precomposed spelling and our code point encoder, we get five divided by four. A dictionary containing the whole order could achieve five bytes per token here. That says nothing about how well it'll handle the rest of the menu.

Suppose a tokenizer averages four bytes per token across a large sample. A thousand tokens might cover about four thousand bytes of similar text. It's an average, so you can't use it as a hard limit. Measure each input before deciding it fits.

## 08:04 09 · Why not use whole words?

$$
{\rm bytes\ stored}\ne{\rm tokens\ counted}
$$

A word table looks attractive until we list the variations. Coffee, coffees, coffeemaker. We could allocate a row to every spelling. Then a new product name arrives, or the customer writes two words together. Our dictionary has no entry.

Here's a compromise. Keep all the bytes available as a fallback and add entries for common groups of bytes. Even a name we've never seen can still be spelled out. Frequent words can become very cheap to represent.

One caution. Fewer tokens doesn't guarantee a smaller file. If every token identifier takes four bytes on disk, three tokens already take twelve bytes. We care about the number of model positions as well as the storage format. Those are different costs.

## 09:04 10 · Test the contract

$$
D(E(s))=s\quad\text{for every test case}
$$

In the lab, start with an empty string, repeated spaces, and a line break. Make the exact string comparison an assertion. Printing both results side by side is a weak test when the difference is an invisible character.

Add both forms of the accent. Print their lengths, their byte lists, and their representations with escape sequences. If your encoder is supposed to preserve the original input, the lists must distinguish the two forms even when the words look identical.

Now we have a reliable starting alphabet. What we're missing is a rule for choosing the larger pieces. Next we'll train that rule on a tiny collection where you can follow every merge with pencil and paper.

