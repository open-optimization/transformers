# %% 01–05 · FLOPs and an ideal lower bound, in seconds
def roof(m,k,n,s=2,P=1e14,W=2e12):
    work=2*m*k*n
    traffic=s*(m*k+k*n+m*n)
    return work,traffic,work/traffic,max(work/P,traffic/W)
assert roof(6,4,5)[:2]==(240,148)
# %% 06–09 · One row versus many
for m in (1,128):
    print(roof(m,4096,4096))
for t in (1024,2048):
    print('Mixing',4*t*t*4096)
print('hours',6*1e8*1e9/2e13/3600,'state bytes',16*1e8)
# %% 10 · Measure local CPU throughput rather than a vendor peak
import torch,statistics,time
torch.set_num_threads(1)
for m in [1,128]:
    x=torch.ones(m,512)
    w=torch.ones(512,512)
    for _ in range(5): y=x@w
    times=[]
    for _ in range(15):
        start=time.perf_counter()
        y=x@w
        times.append(time.perf_counter()-start)
    print(m,roof(m,512,512,4)[0]/statistics.median(times)/1e9,'GFLOP/s')
