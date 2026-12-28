"""
Are the tricks found by the cool search sound? A deep search compares each with the best move.

    python -m makhos.measure.sound_tricks SEED SLACK
"""
# Are the tricks found by the cool search sound? Compare each with the best move by a deep search of both.
import sys,time
import numpy as np
from makhos.engine.alphabeta import AlphaBeta
from makhos.play import cool
from makhos.play.board import moves
from makhos.play.umbrella import find,find_rom,find_grand
cool.SLACK=float(sys.argv[2]); e=AlphaBeta(); b=np.load('data/midlate_starts7.npz')['boards']; n=(b!=0).sum(1); b=b[n>=8]; b=b[np.random.default_rng(int(sys.argv[1])).permutation(len(b))]
end=time.time()+55; R={'both':[],'new':[],'old':[]}; k=0
chance=lambda s:1/(1+np.exp(-s/40))
for x in b:
    if time.time()>end: break
    k+=1; v=cool.tricks(e,x); new=set(np.flatnonzero(v>0).tolist()); old=set(find(x))|set(find_rom(x))|set(find_grand(x))
    if not new|old: continue
    outs,_=moves(x)
    if len(outs)<2: continue
    e.reset(); top=e.search(x,max_nodes=300000)[1]
    for i in new|old:
        e.reset(); s=-e.search(np.ascontiguousarray(-outs[i][::-1],np.int8),max_nodes=300000)[1]
        R['both' if i in new&old else 'new' if i in new else 'old'].append((chance(top)-chance(s),v[i]))
print(k,'boards')
for name,r in R.items():
    if r:
        d=np.array(r); print(f'{name}: {len(d)} tricks, nearly as good as the best move (within 5%): {(d[:,0]<.05).mean():.0%}, within 10%: {(d[:,0]<.1).mean():.0%}, blunders (30%+): {(d[:,0]>.3).mean():.0%}, beauty {d[:,1].mean():.1f}')
