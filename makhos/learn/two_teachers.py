"""
How to mix the answers of two teachers (data/teacher.pt, data/teacher_long.pt), and where they disagree (data/disagree.npz).

    python -m makhos.learn.two_teachers
"""
# Two teachers: how to mix their answers, and where do they disagree? Weights are chosen on half of the held-out games and judged on the other half.
import sys,glob,os
import numpy as np, torch
from torch.nn import functional as F
from makhos.paths import GAMES
from makhos.learn import teacher as T
dev='cuda' if torch.cuda.is_available() else 'cpu'
boards,base,value,outcome,held=T.load_data(dev)
games=np.concatenate([np.load(f)['games'] for f in sorted(glob.glob(os.path.join(GAMES,'*.npz')))])
B=boards.cpu().numpy(); A=[T.answers(p,B,base) for p in ('data/teacher_long.pt','data/teacher.pt')][::-1]  # the better one first, in case we are stopped
n=(boards!=0).sum(1); half=torch.from_numpy(games//20%2==0).to(dev)
goal=0.7*value+0.3*outcome
def m(p,r):
    q=p[r].clamp(1e-6,1-1e-6); return F.binary_cross_entropy(q,outcome[r]).item(),((q-value[r])**2).mean().sqrt().item(),F.binary_cross_entropy(q,goal[r]).item()
pick,judge=held&half,held&~half
mix=lambda w:w*A[1]+(1-w)*A[0]
W=[i/20 for i in range(21)]; best=min(W,key=lambda w:m(mix(w),pick)[2])
by=torch.empty_like(A[0]); used={}
for a,z in((0,6),(7,8),(9,10),(11,12),(13,16)):
    g=(n>=a)&(n<=z); w=min(W,key=lambda w:m(mix(w),pick&g)[2]); used[f'{a}-{z}']=w; by[g]=mix(w)[g]
print(f'{int(pick.sum()):,} to choose, {int(judge.sum()):,} to judge')
for name,p in(('old teacher',A[0]),('new teacher',A[1]),('half and half',mix(.5)),(f'best fixed mix, {best:.0%} new',mix(best)),(f'by pieces {used}',by)):
    print(f'{name:40} outcome loss {m(p,judge)[0]:.4f} error {m(p,judge)[1]:.4f} target loss {m(p,judge)[2]:.4f}',flush=True)
d=(A[0]-A[1]).abs(); v=d[held]; print('disagreement in winning chance: median %.3f, top 5%% %.3f, top 1%% %.3f'%tuple(torch.quantile(v[torch.randperm(len(v),device=dev)[:200000]],torch.tensor([.5,.95,.99],device=dev)).tolist()))
ok=(d>=torch.quantile(d[torch.randperm(len(d),device=dev)[:1000000]],.98))&(n>=6)&~held
i=torch.nonzero(ok)[:,0].cpu().numpy(); u,f=np.unique(B[i],axis=0,return_index=True); i=i[f]
np.savez_compressed('data/disagree.npz',boards=B[i],gap=d.cpu().numpy()[i],old=A[0].cpu().numpy()[i],new=A[1].cpu().numpy()[i],index=i)
print(f'{len(i):,} different positions saved to search deeper; pieces:',np.bincount((B[i]!=0).sum(1)))
