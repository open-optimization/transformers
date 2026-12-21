# 2.1 · Tensors without the guesswork

[Notebook](Lab.ipynb) · [Python](Lab.py) · [Scene transcript](Transcript.md) · [Interactive exercise](Explorer.html)

## Bytes in an activation

Take a tensor with two sequences and width eight. Logical payload counts entries. Physical storage counts distinct allocations. A zero-stride expansion can use the same source location for many logical entries. Cloning an expanded view materializes those entries. In the other direction, a single narrow view can keep the original allocation alive.

**Try it.** For T=128, how much extra storage does a transpose of the original FP32 tensor require for the numbers?

<details><summary>Worked answer</summary>

Zero for a view. A distinct packed copy requires 8192 bytes for its data. Metadata and allocator overhead are excluded from both estimates.

</details>

## 00:00 01 · Two shapes, one allocation

$$
{\rm shape}(X)=(2,3)
$$

Here are six numbers arranged in two rows. Imagine rotating the table so the columns become rows. How many numbers does the computer have to copy? Take a guess. We'll test the answer by changing a single number in the second table.

The first column becomes the first row. The second becomes the second. You might picture the computer picking up all six numbers and putting them back in a different order. PyTorch has a much cheaper option for this particular operation.

It can leave the numbers exactly where they are and change the instructions for finding each one. By the end we'll use those instructions to explain a surprising memory cost inside multi head attention. Start with six integers in a line.

## 01:02 02 · Build a tensor

$$
{\tt arange}(6)\longrightarrow[0,1,2,3,4,5]
$$

Call torch dot a range with the stopping value six. The result starts at zero and stops just before six. Reshape that vector into two rows and three columns. You can replace the second dimension with minus one and let the library infer it.

Why can we infer three? A reshape must preserve the number of entries. Six divided by two gives three. Ask for four rows instead, and no integer number of columns works. Reshaping won't invent missing elements or discard the extra two.

Check three properties whenever a tensor surprises you. Shape describes its axes, data type describes how each number is represented, and device tells you where the computation takes place. Two tensors with identical printed values can differ on all three.

## 02:05 03 · Read the address

$$
{\rm index}=o+i\,s_0+j\,s_1
$$

Put a finger on zero. To get to the next row in the same column, move three places forward in the underlying vector. To move one column right, move just one place. Those distances are called strides. Here they're measured in elements.

The offset tells us where the view starts. Add the row index times its stride, then the column index times its stride. For the entry at row one, column two, we start at zero and move three plus two. That's element five.

Try doing that calculation before you run the cell. Python counts rows and columns from zero. If your result is off by one, check whether you counted the starting position as a step. Keep the six numbers in the same physical order.

## 03:02 04 · Swap the instructions

$$
Y_{ji}=X_{ij}
$$

Now transpose. The new first axis used to be the second axis, so moving one row in the new table costs one step. Moving one column costs three. We simply swapped the sizes and the strides. Nothing in the storage had to move.

Find row two, column one in the new view. Two times one plus one times three still gives five. Same element, different coordinates. Set this entry to ninety nine and inspect the original table. Its bottom right entry changes too.

That's a strong clue that these views share storage. The lab also compares the base storage pointers while both tensors are alive. If you want edits to be independent, clone the tensor. We'll reset our numbers before trying the next operation.

## 04:02 05 · A slice with gaps

$$
X[:,1:]\quad o=1,\quad s=(3,1)
$$

Drop the first column using a basic slice. The view begins one element later, at the number one. Its first row is one and two. The second row is four and five. What happened to three? It still sits between those rows in storage.

The row stride is still three even though the new table has only two columns. A four element slice can keep all six original elements alive. Think about a tiny window cut out of a very large training batch. Keeping that window can retain the entire allocation.

Basic slicing commonly gives you a view. Selecting several rows with a list of indices uses advanced indexing and produces a copy here. Try both in the lab. The printed entries can match even though editing the result has a different effect.

## 05:04 06 · When flattening costs memory

$$
0,\ 3,\ 1,\ 4,\ 2,\ 5
$$

Read the transposed table across each row. The first jump is from zero to three. Next we go from three back to one. Then from one to four. Can a single constant stride describe all of those jumps in a flat vector?

No. A flat view has only one stride. That's why calling view with a single inferred dimension fails on this transpose. Calling reshape instead can succeed because it has permission to allocate a copy when a compatible view doesn't exist.

To make that choice explicit, call contiguous first, then flatten with view. If the input already has the requested layout, contiguous can return it directly. For this transpose it makes a new packed array. Copies like this become important when your arrays contain millions of elements.

## 06:07 07 · Broadcast one bias vector

$$
Y_{btd}=X_{btd}+c_d
$$

Now give each of three tokens four features, and put two sentences in a batch. We want to add the same four offsets to every token. Do we need six separate copies of the vector before we can add it?

Broadcasting aligns shapes from the right. Matching dimensions work. A dimension of one can expand to the other size. Missing leading dimensions behave like ones. Our four offsets line up with the last dimension and can be reused at all six positions.

The resulting sum still needs storage in an ordinary out of place addition. We saved the repeated input. If you wanted one offset per time step instead, make its shape three by one. That last singleton dimension tells the operation which axis you meant.

## 07:06 08 · Name the axes

$$
Y_{bto}=\sum_d X_{btd}W_{do}
$$

In a linear layer, each output feature gets a weighted sum over the input features. Give the axes letters. Batch and time survive. The input feature letter appears in both inputs and disappears from the result, telling us to sum over it.

The lab writes this operation with Einstein summation, then compares it to ordinary matrix multiplication. We also use named axes with einops. Writing out the words batch and time makes a review easier, especially when two different axes happen to have equal sizes.

To summarize each sentence, average over time. This works for our equal lengths. With padding, mask unwanted positions and divide by the valid count. A convenient reduction can silently change the meaning of your features if padded zeros enter the denominator.

## 08:10 09 · Split and rejoin heads

$$
[B,T,Hr]\longleftrightarrow[B,H,T,r]
$$

Let's apply this to attention. Start with two sentences, three tokens each, and eight features. Split each feature vector into two groups of four. At this point the axes are batch, time, head, and feature within a head.

Move the head axis before time so each head can work on its own sequence. Rearranging the original packed tensor this way can use a view. Check that picking a head and a coordinate retrieves the same number you expect in the original row.

After attention produces a fresh packed output in head order, undo the permutation and join the features again. Those groups might no longer be neighbors. This is our original transpose puzzle inside a real model. Inspect strides before assuming the join is free.

## 09:10 10 · The memory bill

$$
{\rm payload}={\rm numel}\times{\rm element\ size}
$$

Predict the payload for the last example in single precision. Multiply all the dimensions. Forty eight entries, each four bytes, give a hundred ninety two bytes. Changing just the representation to a sixteen bit format cuts the logical payload in half.

Two views of that same storage can each report forty eight entries without doubling allocated memory. Conversely, a tiny slice can pin a large allocation. And moving a tensor to another device can create a separate copy even when the shape stays unchanged.

Use the number of entries for a first estimate. Check shared storage when adding estimates together. Then measure peak allocation during the actual computation. In the next episode we'll count something different. How many arithmetic operations does it take to turn those inputs into outputs?

