# %% 01–03 · Start with single bytes, without cross-document pairs
from collections import Counter
words=['rain']*3+['rail']*2+['in']
rows=[list(w.encode()) for w in words]
vocab={i:bytes([i]) for i in range(256)}
rules=[]
# %% 04–06 · Counter preserves encounter order to break ties
def merge(row,pair,k):
    out=[]
    i=0
    while i<len(row):
        if tuple(row[i:i+2])==pair:
            out.append(k)
            i+=2
        else:
            out.append(row[i])
            i+=1
    return out
for k in range(256,259):
    counts=Counter(pair for row in rows for pair in zip(row,row[1:]))
    if not counts: break
    pair=max(counts,key=counts.get)
    rules.append((pair,k))
    vocab[k]=vocab[pair[0]]+vocab[pair[1]]
    rows=[merge(row,pair,k) for row in rows]
    print(k,vocab[k],counts[pair],sum(map(len,rows)))
assert sum(map(len,rows))==9
# %% 07–10 · Freeze and replay
def encode(text):
    row=list(text.encode())
    for pair,k in rules:
        row=merge(row,pair,k)
    return row
def decode(ids):
    return b''.join(vocab[i] for i in ids).decode()
assert merge([97]*5,(97,97),256)==[256,256,97]
assert encode('train')==[116,258]
# %% 11 · A stronger check
assert encode('railing')==[257,108,105,110,103]
for sample in words+['','café','  rail\n','train','railing','東京']:
    print(repr(sample),encode(sample))
    assert decode(encode(sample))==sample
