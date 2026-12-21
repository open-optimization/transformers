# %% 01–04 · CPU experiment with a separate sampling generator
import torch,copy,io
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
data=torch.tensor([0,1,0,2]*100+[0])
def setup():
    model=nn.Embedding(3,3)
    nn.init.zeros_(model.weight)
    return model,torch.optim.Adam(model.parameters(),lr=.15),torch.Generator().manual_seed(24)
def update(model,opt,g):
    ix=torch.randint(len(data)-4,(16,),generator=g)
    rows=data[ix[:,None]+torch.arange(5)]
    opt.zero_grad(set_to_none=True)
    loss=F.cross_entropy(model(rows[:,:4]).reshape(-1,3),rows[:,1:].reshape(-1))
    loss.backward()
    opt.step()
    return ix,loss.item(),model.weight.detach().clone()
# %% 05–08 · Compare the initial loss and limiting full-cycle loss
m,o,g=setup()
for i in range(20):
    _,loss,_=update(m,o,g)
    if i in [0,19]: print(i+1,loss)
print('Full cycle loss',F.cross_entropy(m(data[:4]),data[1:5]).item())
for dt in (torch.float16,torch.bfloat16):
    print(dt,torch.tensor(1.001,dtype=dt).item())
# %% 09–10 · Serialize before taking another step
checkpoint=io.BytesIO()
torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),step=20,rng=g.get_state()),checkpoint)
ref=update(m,o,g)
for restore in [True,False]:
    checkpoint.seek(0)
    saved=torch.load(checkpoint,weights_only=True)
    m2,o2,g2=setup()
    m2.load_state_dict(saved['model'])
    g2.set_state(saved['rng'])
    if restore: o2.load_state_dict(saved['optimizer'])
    ix,loss,w=update(m2,o2,g2)
    assert torch.equal(ix,ref[0]) and loss==ref[1]
    print('Restored Adam?',restore,'Max error',(w-ref[2]).abs().max().item())
    assert torch.equal(w,ref[2])==restore
