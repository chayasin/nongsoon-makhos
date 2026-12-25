"""
Beautiful tricks per game, and the score, of Trickster with different limits against players cloned from people.

    python -m makhos.measure.tricks SECONDS WORKERS "cool=0" "cool=3"
"""
# Trickster with settings side by side against players cloned from people: tricks and beauty per game, and score
import sys,time,random,concurrent.futures as cf
import numpy as np
from makhos.measure import people as P
def pair(job):
    from makhos.play.styles import choose,get_style
    from makhos.play import cool; from makhos.play.board import moves,to_vector
    k,start,settings,nodes,glance,end=job
    if time.time()>end: return None
    R=[]
    for lim in settings:
        T=np.zeros(7)
        for side in(1,-1):
            s=start.clone(); rng=np.random.default_rng(k); pol=P._g['people'][k%len(P._g['people'])]; w=0
            for _ in range(160):
                over,w=s.is_game_over()[:2]
                if over: break
                if s.current_player==side:
                    b=to_vector(s.board,side); t=time.perf_counter(); d=choose(s,get_style('trickster',**lim),P._g['us'],nodes,None,random.Random(k)); T[5]+=time.perf_counter()-t; T[6]+=1
                    if d.reason=='steering': T[4]+=1
                    if d.reason in('umbrella','shot','combination','sacrifice'):
                        a=to_vector(d.state.board,side); outs,_=moves(b); v=max([v for o,v in zip(outs,cool.tricks(P._g['us'],b)) if np.array_equal(o,a)] or [0]); T[1]+=1; T[2]+=v; T[3]+=v>=5
                    s=d.state
                else: s=P.person(s,pol,glance,rng)
            else: w=0
            T[0]+=(w*side+1)/2
        R.append(T/2)
    return R
if __name__=='__main__':
    import glob,os
    from makhos.measure.styles import starting_positions
    sec,wk=float(sys.argv[1]),int(sys.argv[2]); settings=[eval(f'dict({x})') for x in sys.argv[3:]]
    names=sorted(os.path.basename(f) for f in glob.glob('models/makhos_cloned_*.pt')); starts=starting_positions(2000,1); order=np.random.default_rng(1).permutation(len(starts)); end=time.time()+sec+25
    with cf.ProcessPoolExecutor(wk,initializer=P.init,initargs=(names,)) as pool: r=np.array([x for x in pool.map(pair,[(int(k),starts[k],settings,50000,1000,end) for k in order]) if x])
    print(len(r),'pairs')
    for i,x in enumerate(sys.argv[3:]):
        m=r[:,i].mean(0); se=1.96*r[:,i].std(0,ddof=1)/len(r)**.5; d=r[:,i]-r[:,0]; ds=1.96*d.std(0,ddof=1)/len(r)**.5
        print(f'{x or "now":14} score {m[0]:.1%} ±{se[0]:.1%} | per game: tricks {m[1]:.2f} beauty {m[2]:.2f} beautiful(5+) {m[3]:.2f} steered {m[4]:.2f} | {1000*r[:,i,5].sum()/r[:,i,6].sum():.0f} ms/move'+(f' | change: score {d[:,0].mean():+.1%}±{ds[0]:.1%} beauty {d[:,2].mean():+.2f}±{ds[2]:.2f}, 5+ {d[:,3].mean():+.2f}±{ds[3]:.2f}' if i else ''))
