"""Shared character RNN. Run from any directory with Python + NumPy."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
from time import perf_counter
import json, struct, unicodedata
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(name):
    path=ROOT/'data'/name
    return unicodedata.normalize('NFC',path.read_text(encoding='utf8')).rstrip('\n') if path.exists() else ''
def pairs(name):
    return [line.split('\t') for line in read(name).splitlines() if line]

book=read('book.txt')
train=pairs('train.tsv')
if not book.strip():
    raise SystemExit('data/book.txt に学習する本文を追加してください。')
if any(len(row)!=2 or not all(row) for row in train):
    raise SystemExit('train.tsv は質問と返答をタブで区切ってください。')
ABC=''.join(sorted(set(book+''.join(q+a for q,a in train))))
ids={c:i for i,c in enumerate(ABC)}
EOS,BOS,SEP,TEXT=range(len(ABC),len(ABC)+4)
H,SEED=64,42
rng=np.random.default_rng(SEED)
def encode(s):
    return [ids.get(c,TEXT) for c in s]
def prompt(q):
    return [BOS,*encode(q),SEP]

def batch(pairs):
    # 列ごとに一問。質問と末尾の余白は損失から除く。
    seq = [prompt(q)+list(map(ABC.index,a))+[EOS] for q,a in pairs]
    x = np.full((max(map(len,seq)),len(seq)), EOS)
    for i,s in enumerate(seq):
        x[:len(s),i] = s
    active = (x[:-1] == SEP).cumsum(axis=0).astype(bool) & (x[:-1] != EOS)
    return x[:-1], x[1:][active], active

def init():
    rng = np.random.default_rng(SEED)
    def rand(m,n):
        return rng.normal(0, 1/np.sqrt(H), (m,n)).astype('f')
    return [rand(TEXT+1,H), rand(H,H), np.zeros(H,'f'), rand(H,EOS+1), np.zeros(EOS+1,'f')]

def gradient(params, x, targets, active):
    W, R, b, U, c = params
    h = np.zeros((len(x)+1, x.shape[1], H), 'f')
    for t, token in enumerate(x):
        h[t+1] = np.tanh(W[token] + h[t] @ R + b)
    states = h[1:][active]
    z = states @ U + c
    p = np.exp(z-z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    rows = np.arange(len(targets))
    loss = -np.log(p[rows,targets]).mean()
    p[rows,targets] -= 1
    p /= len(targets)
    dh = np.zeros_like(h)
    dh[1:][active] = p @ U.T
    # BPTT。質問を読んだときの状態にも誤差を伝える。
    dW, dR, db = map(np.zeros_like, (W,R,b))
    for t in reversed(range(len(x))):
        dz = dh[t+1] * (1-h[t+1]**2)
        np.add.at(dW, x[t], dz)
        dR += h[t].T @ dz
        db += dz.sum(axis=0)
        dh[t] += dz @ R.T
    return loss, [dW,dR,db,states.T @ p,p.sum(axis=0)]

def reply(params, q, chat=True):
    W,R,b,U,c = params
    h = np.zeros(H,'f')
    for i in (prompt(q) if chat else [TEXT,*encode(q)]):
        h = np.tanh(W[i]+h@R+b)
    answer = ''
    for _ in range(32):
        i = (h@U+c).argmax()
        if i == EOS:
            break
        answer += ABC[i]
        h = np.tanh(W[i]+h@R+b)
    return answer

def chunks(s):
    # Teacher forcing. Exclude unseen targets from loss, use TEXT for unknown input.
    n=(len(s)+31)//32
    x=np.full((33,n),EOS)
    for i in range(n):
        seq=[TEXT]+encode(s[i*32:i*32+32])
        x[:len(seq),i]=seq
    active=x[1:]<EOS
    return x[:-1],x[1:][active],active

def fit(p,steps,lr,chat=None):
    m,v=[list(map(np.zeros_like,p)) for _ in range(2)]
    for step in range(1,steps+1):
        start=int(rng.integers(min(len(book),32)))
        x,y,mask=chunks(book[start:])
        cols=rng.choice(x.shape[1],min(32,x.shape[1]),replace=False)
        X=x[:,cols]
        M=mask[:,cols]
        full=np.full_like(x,EOS)
        full[mask]=y
        targets=full[:,cols]
        _,grads=gradient(p,X,targets[M],M)
        if chat is not None:
            _,other=gradient(p,*chat)
            grads=[.3*g+.7*d for g,d in zip(grads,other)]
        for j,g in enumerate(grads):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            p[j]-=lr*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)

if __name__=='__main__':
    start=perf_counter()
    p=init()
    test=pairs('eval.tsv')
    assert set(dict(train)).isdisjoint(dict(test))
    held=chunks(read('holdout.txt'))
    stages=[(0,0,None),(140,.005,None)]
    if train:
        stages.append((200,.004,batch(train)))
    for step,lr,dialog in stages:
        fit(p,step,lr,dialog)
        if len(held[1]):
            print('holdout',len(held[1]),gradient(p,*held)[0])
        for name,rows in [('train',train),('eval',test)]:
            if rows:
                print(name,sum(reply(p,q)==a for q,a in rows),'/',len(rows))
    flat=np.concatenate([a.ravel() for a in p]).astype('<f4')
    assert np.isfinite(flat).all()
    header=json.dumps(dict(chars=ABC,h=H),ensure_ascii=False).encode()
    raw=b'RNN2'+struct.pack('<I',len(header))+header+flat.tobytes()
    (ROOT/'weights.bin').write_bytes(raw)
    print(len(ABC),len(flat),len(raw),perf_counter()-start)
