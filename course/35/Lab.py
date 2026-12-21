# %% 01–04 · Dense decoder with tied input/output weights and fixed RoPE
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(35)
torch.set_num_threads(1)
d,V,L=256,8192,6
def rotate(x):
    t=torch.outer(torch.arange(x.size(-2)),10000.**(-torch.arange(0,64,2)/64))
    a,b=x[...,::2],x[...,1::2]
    return torch.stack((a*t.cos()-b*t.sin(),a*t.sin()+b*t.cos()),-1).flatten(-2)
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1,self.n2=nn.RMSNorm(d),nn.RMSNorm(d)
        self.qkv=nn.Linear(d,3*d,bias=False)
        self.output=nn.Linear(d,d,bias=False)
        self.ff=nn.Sequential(nn.Linear(d,4*d,bias=False),nn.GELU(),nn.Linear(4*d,d,bias=False))
    def forward(self,x):
        b,t,_=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(b,t,3,4,64).permute(2,0,3,1,4)
        h=F.scaled_dot_product_attention(rotate(q),rotate(k),v,is_causal=True)
        u=x+self.output(h.transpose(1,2).reshape(b,t,d))
        return u+self.ff(self.n2(u))
model=nn.Sequential(nn.Embedding(V,d),*[Block() for _ in range(L)],nn.RMSNorm(d))
def logits(ids):return F.linear(model(ids),model[0].weight)
# %% 05–06 · Recompute for alternative widths before allocating
def count(width,layers):
    return 12*layers*width**2+V*width+(2*layers+1)*width
n=sum(p.numel() for p in model.parameters())
assert count(d,L)==n==6819072
print(n,count(192,12),divmod(7000000-n,d))
# %% 07–09 · Stability and forbidden scores
scores=torch.tensor([1000.,1001.])
print(scores.softmax(0),scores.logsumexp(0))
assert torch.isinf(scores.exp()).all()
masked=torch.tensor([0.,-torch.inf])
assert (10*torch.tanh(masked/10)).softmax(0)[1]>0
# %% 10 · A new last token cannot change the earlier row scores
model.eval()
with torch.no_grad():
    a,b=[logits(torch.tensor([[0,1,i]])) for i in [2,3]]
    torch.testing.assert_close(a[:,:2],b[:,:2])
    assert not torch.allclose(a[:,2],b[:,2])
print('Causal test passed')
