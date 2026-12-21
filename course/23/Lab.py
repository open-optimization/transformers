# %% 01–04 · Scalar derivatives
import torch
torch.set_default_dtype(torch.float64)
x,w,b=[torch.tensor(v,requires_grad=True) for v in (3.,2.,1.)]
def loss(x,w,b):return .5*(x*w+b-5)**2
loss(x,w,b).backward()
assert (w.grad,b.grad,x.grad)==(6,2,4)
print((loss(3,2.01,1)-loss(3,1.99,1))/.02)
loss(x,w,b).backward()
assert w.grad==12
# %% 05 · Two kinds of accumulation
w.grad=None
(w*w+w).backward()
assert w.grad==5
# %% 06–08 · Verify both matrix derivatives
torch.manual_seed(23)
for m,k,n in [(2,3,5),(1,3,2)]:
    X=torch.randn(m,k,requires_grad=True)
    W=torch.randn(k,n,requires_grad=True)
    G=torch.randn(m,n)
    ((X@W)*G).sum().backward()
    torch.testing.assert_close(X.grad,G@W.T)
    torch.testing.assert_close(W.grad,X.T@G)
# %% 09–10 · A correct derivative can still overshoot
for eta in [.05,.25]:
    print(eta,loss(3,2-6*eta,1-2*eta))
assert torch.autograd.gradcheck(lambda a,c:((a@c)*G).sum(),(X,W))
