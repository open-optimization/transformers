# Coverage and further reading

These are independently authored lessons. The numbering groups the topics of [CS336 Spring 2025](https://cs336.stanford.edu/spring2025/) and [Spring 2026](https://cs336.stanford.edu/) into shorter units. [CME295 Autumn 2026](https://cme295.stanford.edu/syllabus/) gives a complementary perspective. The first three units introduce the subjects below. They do not reproduce the Stanford assignments, administrative content or every research comparison.

| Reference topic | Course experiment | Further practice |
|---|---|---|
| 1.1 · Prediction | Fit a smoothed distribution and test a changed distribution | [3Blue1Brown overview](https://www.youtube.com/watch?v=LPZh9BOjkQs) |
| 1.2 · Data, compute, scaling and alignment | Compare event and page frequencies. Compute masked loss | [Karpathy overview](https://www.youtube.com/watch?v=7xTGNNLPyMI) |
| 1.3 · Code points, bytes, words | Compare two spellings of an accent | [Tokenizer walkthrough](https://www.youtube.com/watch?v=zduSFxRajkE) |
| 1.4 · Byte pair encoding | Train three merges and test exact IDs | [Hugging Face BPE](https://huggingface.co/learn/llm-course/en/chapter6/5) |
| 2.1 · Storage, broadcasting, einsum and rearrangement | Predict which reshape copies storage | [Tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html) |
| 2.2 · FLOPs, bytes, arithmetic intensity | Locate the crossover for an illustrative machine. Benchmark CPU matmul | [Memory-aware attention](https://www.youtube.com/watch?v=gMOAud7hZg4) |
| 2.3 · Gradient cost | Test manual gradients and finite differences | [Autograd](https://www.youtube.com/watch?v=M0fX15_-xrY) and [micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) |
| 2.4 · Modules, batches, training and precision | Restore a training step with and without Adam state | [PyTorch quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html) |
| 3.1 · Attention prerequisite | Derive the scaling factor and test for leakage | [Original paper](https://arxiv.org/abs/1706.03762) |
| 3.2 · Heads and context | Compare cached and dense local attention | [GQA](https://arxiv.org/abs/2305.13245) |
| 3.3 · Position | Catch signed rotation and cache reset errors | [RoFormer](https://arxiv.org/abs/2104.09864) |
| 3.4 · Architecture | Compare normalization, gated activations and serial or parallel branches | [Normalization](https://arxiv.org/abs/2002.04745), [GLU variants](https://arxiv.org/abs/2002.05202) and [implementation walkthrough](https://www.youtube.com/watch?v=oM4VmoabDAI) |
| 3.5 · Hyperparameters and stability | Build a small decoder, verify tying, count and causality | [Stanford architecture slides](https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf) |

## Scope

The data, scaling and alignment examples are small calculations. The tokenizer deliberately uses pre-split inputs. The systems examples run on CPU. Accelerator synchronization, memory mapping, mixed precision training and efficiency at scale are discussed rather than benchmarked on a GPU. The final decoder has random weights. It tests the architecture and does not claim language quality. The detailed experiments in the papers and the Stanford programming projects are further study.

## How to check your understanding

1. Encode an unseen string by hand and predict both its exact IDs and its decoded text.
2. Estimate memory and work before benchmarking. Deliberately omit the optimizer state and locate the first difference after a restart.
3. Recompute the parameter budget without tying. Change a future token and test all earlier logits. Explain why this test alone cannot detect a missing position signal.
