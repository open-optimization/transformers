# %% 01–04 · Count events and pages independently
from collections import Counter
from math import exp,log
events=['late']*6+['early']*3+['here']
pages=list(enumerate(events))+[(0,'late')]*9
print(Counter(x for i,x in pages),Counter(dict(pages).values()))
train=[p for p in pages if p[0]<8]
test=[p for p in pages if p[0]>=8]
assert set(dict(train)).isdisjoint(dict(test))
a,b=map(set,['train late today'.split(),'train early today'.split()])
print('Jaccard',len(a&b)/len(a|b))
# %% 05–07 · Budget and a hypothetical scaling curve
for n in [10**6,2*10**6]:
    print(n,6e13/(6*n),'tokens')
for compute in [1,4,16]:
    print(compute,2+1/compute**.5)
# %% 08–09 · Mask targets, then model preferences
losses=[4,3,2,1,.2]
mask=[0,0,1,1,1]
print(sum(x*y for x,y in zip(losses,mask))/sum(mask))
print(1/(1+exp(-log(3))))
# %% 10 · Break down success by task
scores={'known':8,'missing':2,'unverifiable':9}
print('Overall',sum(scores.values())/30,'Weakest',min(scores,key=scores.get))
