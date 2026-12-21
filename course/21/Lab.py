# %% 01–05 · Views, storage and slices
import torch
from einops import rearrange, reduce
from jaxtyping import Float
def same(a,b):
    return a.untyped_storage().data_ptr()==b.untyped_storage().data_ptr()
x=torch.arange(6).reshape(2,3)
y=x.T
print(x.stride(),y.stride(),x[:,1:].storage_offset())
y[2,1]=99
assert x[1,2]==99 and same(x,y)
y[2,1]=5
assert same(x,x[:,1:]) and not same(x,x[:,[1,2]])
# %% 06 · Does flattening need to copy?
try:
    y.view(-1)
except RuntimeError:
    print('A single stride cannot represent this order.')
assert not same(x,y.reshape(-1))
# %% 07–08 · Name the surviving axes
def project(x:Float[torch.Tensor,'batch time width'],w:Float[torch.Tensor,'width out']):
    return torch.einsum('btd,do->bto',x,w)
x=torch.arange(24.).reshape(2,3,4)+torch.ones(4)
w=torch.ones(4,5)
torch.testing.assert_close(project(x,w),x@w)
print(reduce(x@w,'b t o -> b o','mean'))
# %% 09–10 · Join after a fresh allocation
x=torch.arange(48.).reshape(2,3,8)
h=rearrange(x,'b t (h d) -> b h t d',h=2)
packed=h.contiguous()
joined=rearrange(packed,'b h t d -> b t (h d)')
torch.testing.assert_close(x,joined)
print(same(h,x),same(joined,packed),x.numel()*x.element_size())
