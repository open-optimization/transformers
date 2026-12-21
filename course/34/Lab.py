# %% 01 Track one token
import numpy as np
x = np.array([3.,4.])
# %% 02 Two residual additions
def residual(x,delta):
    assert x.shape == delta.shape
    return x+delta
# %% 03 Normalize a copy
def norm(x,eps=1e-8):
    return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)
print(norm(x))
assert np.isfinite(norm(np.zeros(2))).all()
# %% 04 Mix projected values
def soft(z):
    e = np.exp(z-z.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)
v = np.array([[0.,0],[2,0],[0,4]])
message = soft(np.log([1.,2,1])) @ v
u = residual(x,message)
np.testing.assert_allclose(u,[4,5])
# %% 05 Work inside one row
W1 = np.array([[1.,0],[-1,1],[1,-1]])
W2 = np.array([[1.,0,0],[0,1,-1]])
def feed(u):
    return np.maximum(norm(u) @ W1.T,0) @ W2.T
print(residual(u,feed(u)))
np.testing.assert_allclose(u+feed(u),u+np.array([4,1])/np.sqrt(20.5))
# %% 06 Rerun downstream operations after each intervention
for attention_on in [0,1]:
    for network_on in [0,1]:
        state = x + attention_on*message
        print(attention_on,network_on,state + network_on*feed(state))
# %% 07 An independent end-to-end example with learned-map shapes
rng = np.random.default_rng(4)
Wq,Wk,Wv,Wo = rng.normal(size=(4,2,2))/np.sqrt(2)
def block(X):
    Z = norm(X)
    S = (Z @ Wq) @ (Z @ Wk).T / np.sqrt(2)
    A = soft(np.where(np.tri(len(X)),S,-np.inf))
    U = X + A @ (Z @ Wv) @ Wo
    return U + feed(U)
X = np.array([[1.,0],[0,1],[3,4]])
Y = block(block(X))
np.testing.assert_allclose(Y[:2],block(block(X[:2])))
print('Random two-token prediction',soft(norm(Y[-1]) @ rng.normal(size=(2,2))))
print('Designed example',soft(np.log([3.,1.])))
# %% 08–09 · LayerNorm and RMSNorm have different symmetries
def center(x):return (x-x.mean())/x.std()
np.testing.assert_allclose(center(x),center(x+100))
assert not np.allclose(norm(x),norm(x+100))
# %% 10–12 · Compare activation values and budget
from math import erf
for t in [-1,0,1,2]:
    print('x, ReLU, GELU, SiLU',t,max(0,t),t*(1+erf(t/np.sqrt(2)))/2,t/(1+np.exp(-t)))
assert 2*768*3072==3*768*2048
# %% 13 · Parallel versus serial
print('Parallel',x+message+feed(x),'Serial',u+feed(u))
