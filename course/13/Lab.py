# %% 01–04 · Code points and normalization
import unicodedata as ud
s='café'
t=ud.normalize('NFD',s)
assert s!=t and ud.normalize('NFC',t)==s
for text in [s,t,'two  spaces','a\tb\n','', '東京']:
    ids=list(map(ord,text))
    assert ''.join(map(chr,ids))==text
    print(ascii(text),ids,list(text.encode()))
# %% 05–07 · Reassemble the payload
print(100000*768*2,'bytes')
x,y='é'.encode()
assert (x&31)*64+(y&63)==ord('é')
try:
    bytes([x]).decode()
except UnicodeDecodeError:
    print('An incomplete character cannot be decoded yet.')
# %% 08–10 · Compression and round trips
for text in [s,t,'',' x  y\n','東京']:
    raw=list(text.encode('utf8'))
    assert bytes(raw).decode('utf8')==text
    print(repr(text),len(raw)/len(text) if text else 'undefined')
assert ' '.join('a  b'.split())!='a  b'
