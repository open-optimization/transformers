# %% 01 The period stays put
import numpy as np
order = [2,1,0,3]
words = np.array(['dogs','chase','cats','.'])
print(words,words[order])
# %% 02 The same terms in a different order
w = np.array([.5,.25,.2,.05])
v = np.array([2,0,-1,0])
assert np.isclose(w @ v,w[order] @ v[order])
print(w @ v)
# %% 03 Rotations use degrees in this lab
def R(deg):
    t = np.deg2rad(deg)
    c,s = np.cos(t),np.sin(t)
    return np.array([[c,-s],[s,c]])
def score(q,k,m,n,step=30):
    return (R(m*step) @ q) @ (R(n*step) @ k)
# %% 04 Raw scores
x = np.array([1.,0])
print(score(x,x,3,0),score(x,x,3,2))
np.testing.assert_allclose(score(x,x,3,2),np.sqrt(3)/2)
# %% 05 Common shifts
for s in [1,2,1000]:
    assert np.isclose(score(x,x,3+s,2+s),score(x,x,3,2))
# %% 06 Signed identity
assert np.isclose(score(x,[0,1],3,2),.5)
rng = np.random.default_rng(3)
for _ in range(100):
    q,k = rng.normal(size=(2,2))
    m,n = rng.integers(0,100,size=2)
    assert np.isclose(score(q,k,m,n),q @ R(30*(n-m)) @ k)
# %% 07 Two frequencies and a cached last row
for gap in [0,12,72]:
    print(gap,sum(score(x,x,gap,0,t) for t in [30,5]))
Q,K = rng.normal(size=(2,5,2))
qr,kr = [np.stack([R(i*30) @ row for i,row in enumerate(M)]) for M in [Q,K]]
cached = [R(30*i) @ k for i,k in enumerate(K)]
np.testing.assert_allclose((qr @ kr.T)[-1],np.array(cached) @ (R(120) @ Q[-1]))
