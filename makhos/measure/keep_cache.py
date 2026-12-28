"""
Master with the cache kept between moves against Master without.

    python -m makhos.measure.keep_cache PAIRS NODES WORKERS SEED
"""
# Master with the kept cache against Master without it: same opening for both colours, same positions searched per move
import sys,random,math,time,concurrent.futures as cf
import numpy as np
def init():
    global A,B
    from makhos.engine.alphabeta import AlphaBeta
    from makhos.play.styles import choose; from makhos.engine.rules import MakhosState
    A,B=AlphaBeta(),AlphaBeta(); choose(MakhosState(),'master',A,1000)
def pair(job):
    seed,nodes=job
    from makhos.play.styles import choose; from makhos.engine.rules import MakhosState
    rng=random.Random(seed); s0=MakhosState()
    for _ in range(rng.randrange(4,9)):
        s0.make_move(rng.choice(s0.get_legal_moves()))
        if s0.is_game_over()[0]: return None
    out=[];sec=[0,0];mv=[0,0]
    for keeper in (1,-1):
        s=s0.clone(); A.reset(); B.reset(); r=0
        for ply in range(200):
            over,w=s.is_game_over()[:2]
            if over: r=0 if not w else (1 if w==keeper else -1); break
            k=s.current_player==keeper; t=time.perf_counter(); s=choose(s,'master',A if k else B,nodes,rng=random.Random(ply),keep=k).state; sec[k]+=time.perf_counter()-t; mv[k]+=1
        out.append((r+1)/2)
    return out,sec,mv
if __name__=='__main__':
    n,nodes,w,base=map(int,sys.argv[1:5])
    with cf.ProcessPoolExecutor(w,initializer=init) as p: R=[r for r in p.map(pair,[(base+i,nodes) for i in range(n)]) if r]
    s=np.array([r[0] for r in R]); print(f'{nodes} positions per move, {2*len(s)} games: +{(s==1).sum()} ={(s==.5).sum()} -{(s==0).sum()} | kept cache {s.mean():.1%} ± {1.96*s.mean(1).std(ddof=1)/math.sqrt(len(s)):.1%} | ms per move: kept {1000*sum(r[1][1] for r in R)/sum(r[2][1] for r in R):.1f}, emptied {1000*sum(r[1][0] for r in R)/sum(r[2][0] for r in R):.1f}')
