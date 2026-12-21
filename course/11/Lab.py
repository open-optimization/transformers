# %% 01–04 · Fit three outcomes
import numpy as np
def forecast(counts,alpha=0):
    a=np.array(counts,float)+alpha
    return a/a.sum()
def loss(p,targets):
    with np.errstate(divide='ignore'):
        return -np.log(p[targets]).mean()
p=forecast([6,3,1])
train=np.repeat(np.arange(3),[6,3,1])
print(p,loss(p,train))
assert loss(p,train)<np.log(3)
# %% 05–08 · The chain rule and temperature
print('Continuation probability',np.prod([.5,.4,.6]))
print('Inputs and targets',list(zip('the train is'.split(),'train is late'.split())))
def sample_probs(T):
    return forecast(np.exp(np.log(p)/T))
np.testing.assert_allclose(sample_probs(.5),np.array([36,9,1])/46)
# %% 09–10 · A different test distribution
test=[0,2,1]
print(loss(p,test),np.exp(loss(p,test)),loss(forecast([5,3,2]),test))
assert loss(p,test)>np.log(3)
# %% 11–12 · Give cancellation a nonzero probability
for alpha in [0,1]:
    q=forecast([6,3,1,0],alpha)
    print(q,loss(q,test),loss(q,test+[3]))
    assert np.isfinite(loss(q,test+[3])) == (alpha>0)
