"""How attention works. Run in order with Python 3 and NumPy."""

# %% Scene 01 · One word, two meanings   [00:05]
print("\nScene 01 · One word, two meanings")
import numpy as np
sentences = ['The seal swam under the ice.', 'The seal broke when I opened the envelope.']
print(*sentences, sep='\n')

# %% Scene 02 · The hidden ending   [00:25]
print("\nScene 02 · The hidden ending")
words, other = [s.split()[:3] for s in sentences]
print([(i, words[:i] == other[:i]) for i in range(1, 4)])

# %% Scene 03 · Two competing messages   [00:49]
print("\nScene 03 · Two competing messages")
scores = np.array([0.0, 1.1])
print(dict(zip(words[1:], scores)))

# %% Scene 04 · Softmax and the zero score   [01:16]
print("\nScene 04 · Softmax and the zero score")
def soft(s):
    s = np.asarray(s, float)
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
a = soft(scores)
print(a)
assert np.allclose(a, soft(scores + 5))

# %% Scene 05 · A weighted average   [01:41]
print("\nScene 05 · A weighted average")
values = np.array([0.0, 2.0])
print(a @ values, np.round(a, 2) @ values)

# %% Scene 06 · Scores versus values   [02:07]
print("\nScene 06 · Scores versus values")
print(np.round(a, 2) @ [0, 4], soft([0, 0]) @ values)
assert np.isclose(a @ [2, 2], 2)

# %% Scene 07 · Predicting the next word   [02:31]
print("\nScene 07 · Predicting the next word")
print('Visible:', words[:2], 'Target:', words[2])
assert words[:2] == other[:2]

# %% Scene 08 · Reading one position   [02:57]
print("\nScene 08 · Reading one position")
print([(words[1], source) for source in words])

# %% Scene 09 · Learned projections   [03:33]
print("\nScene 09 · Learned projections")
Q = np.sqrt(2) * np.array([[0, 1], [1, 0], [1, 1]])
K = np.array([[2.0, 1], [0, 2], [1, -1]])
V = np.array([[2.0, 0], [0, 0], [0, 2]])
X = np.eye(3)
print(X @ Q, X @ K, X @ V, sep='\n')

# %% Scene 10 · Dot products   [04:13]
print("\nScene 10 · Dot products")
raw = Q[1] @ K.T
print(raw)
assert np.isclose(Q[1] @ [2, 9], raw[0])

# %% Scene 11 · Scaling the scores   [04:53]
print("\nScene 11 · Scaling the scores")
s = raw / np.sqrt(K.shape[1])
print(s)
assert np.allclose(s, [2, 0, 1])

# %% Scene 12 · Softmax weights   [05:31]
print("\nScene 12 · Softmax weights")
w = soft(s)
print(w, w[0] / w[2])
assert np.isclose(w[0] / w[2], np.e)

# %% Scene 13 · Score sensitivity   [06:10]
print("\nScene 13 · Score sensitivity")
for beta in [0, 1, 2, 4]:
    print(beta, soft(beta * s))

# %% Scene 14 · Why divide by a square root?   [06:52]
print("\nScene 14 · Why divide by a square root?")
rng = np.random.default_rng(13)
for d in [4, 16, 64]:
    z = (rng.normal(size=(12000, d)) * rng.normal(size=(12000, d))).sum(1)
    print(d, z.std(), (z / np.sqrt(d)).std())

# %% Scene 15 · Combining values   [07:38]
print("\nScene 15 · Combining values")
y = w @ V
print(y)
assert np.isclose(2 - y.sum(), 2 * w[1])

# %% Scene 16 · Keys versus values   [08:16]
print("\nScene 16 · Keys versus values")
V2 = V.copy()
V2[0, 1] += 1
print(w @ V2 - y)
print(soft(s + [-3, 0, 0]) @ V)
assert np.allclose(w @ V2 - y, [0, w[0]])

# %% Scene 17 · Matrix attention   [08:53]
print("\nScene 17 · Matrix attention")
S = Q @ K.T / np.sqrt(Q.shape[1])
A = soft(S)
Y = A @ V
print(S, A, Y, sep='\n')
assert np.allclose(A.sum(1), 1) and np.allclose(Y[1], y)

# %% Scene 18 · The causal mask   [09:37]
print("\nScene 18 · The causal mask")
keep = np.tri(3, dtype=bool)
B = soft(np.where(keep, S, -np.inf))
Z = B @ V
print(B, Z, sep='\n')
assert np.allclose(Z[1], [1.761594, 0])

# %% Scene 19 · Testing for leaks   [10:14]
print("\nScene 19 · Testing for leaks")
for future in [1, 6, 20]:
    row = np.array([2.0, 0.0, future])
    bad = soft(row) * keep[1]
    good = soft(np.where(keep[1], row, -np.inf))
    print(future, bad @ V, good @ V)
    assert np.allclose(good @ V, Z[1])

# %% Scene 20 · NumPy implementation   [10:55]
print("\nScene 20 · NumPy implementation")
def attention(Q, K, V, causal=False):
    S = Q @ K.T / np.sqrt(Q.shape[-1])
    if causal:
        keep = np.tri(*S.shape, dtype=bool)
        S = np.where(keep, S, -np.inf)
    E = np.exp(S - S.max(axis=1, keepdims=True))
    A = E / E.sum(axis=1, keepdims=True)
    return (A, A @ V)
print(attention(Q, K, V, True)[1])
np.testing.assert_allclose(attention(Q, K, V)[1], Y)
np.testing.assert_allclose(attention(Q, K, V, True)[1], Z)

# %% Scene 21 · Identical prefixes   [11:41]
print("\nScene 21 · Identical prefixes")
for seed in range(100):
    q1, k1, v1 = (Q.copy(), K.copy(), V.copy())
    q1[2], k1[2], v1[2] = np.random.default_rng(seed).normal(size=(3, 2)) * 100
    np.testing.assert_array_equal(attention(q1, k1, v1, True)[1][:2], Z[:2])
print('100 prefix tests passed')

# %% Scene 22 · Recovering a score gap   [12:15]
print("\nScene 22 · Recovering a score gap")
gap = np.log(3)
print(gap)
assert np.isclose(soft([0, gap]) @ [0, 2], 1.5)
assert np.isclose(soft([0, gap]) @ values, 1.5)
