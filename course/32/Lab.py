# %% 01 Two clues
import numpy as np
X = np.array([[1.,0,1],[0,1,1],[0,0,1]])
print("seal, swam, upstream", X)
# %% 02 Single budget
V = X[:,:2]
print([.4,.4,.2] @ V)
assert .8 + .8 > 1
# %% 03 Independent budgets
h = np.array([[.8,.1,.1],[.1,.8,.1]])
print(np.diag(h @ V))
# %% 04 Inverse softmax
def soft(s):
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    return e/e.sum(axis=-1, keepdims=True)
def gap(p):
    return np.log(2*p/(1-p))
np.testing.assert_allclose(soft([gap(.8),0,0]),h[0])
# %% 05 Learned maps with one column per head
Q = X @ np.array([[0,0],[0,0],[1,1]])
K = X @ (np.eye(3,2)*gap(.8))
A = soft(Q[-1,:,None] * K.T)
np.testing.assert_allclose(A,h)
print(A)
# %% 06 Join and project
W = np.array([[1,1],[1,-1]])
for p in [.8,.5]:
    A[1] = soft([0,gap(p),0])
    joined = (A*V.T).sum(axis=1)
    print(joined, joined @ W)
    np.testing.assert_allclose(joined @ W,[.8+p,.8-p],atol=1e-12)
# %% 07 Full two-head causal calculation with fixed parameters
rng = np.random.default_rng(2)
weights = [rng.normal(size=(8,8))/np.sqrt(8) for _ in range(4)]
def multi(x):
    q,k,v = [(x @ w).reshape(len(x),2,4).transpose(1,0,2) for w in weights[:3]]
    s = q @ k.transpose(0,2,1)/2
    a = soft(np.where(np.tri(len(x)),s,-np.inf))
    return (a @ v).transpose(1,0,2).reshape(len(x),8) @ weights[3]
x = rng.normal(size=(3,8))
print(multi(x))
np.testing.assert_allclose(multi(x)[:2],multi(x[:2]))
# %% 08–10 · Cache bytes with selective eviction
def mib(groups,local=0):
    return 2*2*groups*128*((32-local)*4096+local*1024)/2**20
print([mib(g) for g in [32,8,1]],mib(8,24))
assert mib(8,24)==224
# %% 11–13 · Incremental local attention matches full masked output
print(soft(np.array([[0,np.log(3)],[0,-np.log(3)]])))
q,k,v=rng.normal(size=(3,12,4))
for window in [1,3,12]:
    delta=np.arange(len(q))[:,None]-np.arange(len(q))
    a=soft(np.where((delta>=0)&(delta<window),q@k.T/2,-np.inf))
    cached=[]
    for i,row in enumerate(q):
        s=slice(max(0,i-window+1),i+1)
        cached.append(soft(row@k[s].T/2)@v[s])
    np.testing.assert_allclose(cached,a@v,atol=1e-12)
