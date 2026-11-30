"""Compositional multi-output constraint solving over fuzzy fields and object predicates."""
import numpy as np
from itertools import product
from collections import Counter
import advanced as A,base as B,compose as C,structural as S

def solve(support,queries,oldrows):
 gs=[A.Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];qs=[A.Scene(q) for q in queries];g=gs[0];y=ys[0];out={S.key([S.arr(a) for a in r['pred']]):{k:v for k,v in r.items() if k!='correct'} for r in oldrows};stats=Counter();adds=Counter()
 if not all(t.x.shape==v.shape for t,v in zip(gs,ys)):return list(out.values()),{},{}
 cs=sorted(set(int(c) for t,v in zip(gs,ys) for c in np.unique(v[t.x!=v])))
 if not 2<=len(cs)<=5:return list(out.values()),{},{}
 # On a pixel initially of the intended color, painting is irrelevant. All other positives/negatives are constrained.
 cons={c:[((t.x!=c)&(v==c),v!=c) for t,v in zip(gs,ys)] for c in cs}
 banks={c:{} for c in cs}
 def offer(c,name,fn,cost):
  masks=[fn(t) for t in gs]
  if not all(np.all(m[p]) and not np.any(m[n]) for m,(p,n) in zip(masks,cons[c])):return
  ps=[fn(q) for q in qs];key=S.key([a.astype(np.int8) for a in ps]);bank=banks[c]
  if key not in bank or cost<bank[key][0]:bank[key]=(cost,name,ps)
 for r,f,s in product(('fg','bg','rare','common')+tuple(S.colors(g.x)),A.FAMILIES,(1,2,3,4,5)):
  a=g.advanced(r,f,s);stats['fields']+=1
  for c in cs:
   for pol in (0,1):
    p,n=cons[c][0];p,n=(n,p) if pol else (p,n);lo=float(a[n].max()) if n.any() else -1;hi=float(a[p].min()) if p.any() else 2
    stats['constraints']+=1
    if lo>=hi:continue
    for t,(p,n) in zip(gs[1:],cons[c][1:]):
     b=t.advanced(r,f,s);p,n=(n,p) if pol else (p,n);lo=max(lo,float(b[n].max())) if n.any() else lo;hi=min(hi,float(b[p].min())) if p.any() else hi
     if lo>=hi:break
    if lo>=hi:continue
    ths=sorted([t for t in A.THRESHOLDS if lo<t<=hi],key=lambda t:abs(t-.5))[:2]
    if not ths and 0<=hi<=1 and hi>max(0,lo):ths=[(max(0,lo)+hi)/2]
    for th in ths:offer(c,(r,f,s,th,pol),lambda t: (t.advanced(r,f,s)>=th)^bool(pol),2.5+.1*s+.1*pol)
 # General relational and object predicate alternatives.
 for e in C.PRIMS:
  if e[0]=='field':continue
  a=g.get(e);stats['object_predicates']+=1
  for c in cs:
   p,n=cons[c][0]
   if np.all(a[p]) and not np.any(a[n]):offer(c,e,lambda t:t.get(e),C.cost(e))
 # Each independent rule must be present; mutually inconsistent masks are rejected.
 if all(banks[c] for c in cs):
  for rules in product(*(sorted(banks[c].values(),key=lambda a:a[0])[:3] for c in cs)):
   stats['joint_programs']+=1;pred=[]
   for j,q in enumerate(qs):
    z=q.x.copy();claimed=np.zeros_like(z,bool);ok=True
    for c,(_,name,ps) in zip(cs,rules):
     m=ps[j]
     if np.any(claimed&m&(z!=c)):ok=False;break
     z[m]=c;claimed|=m
    if not ok:break
    pred.append(z)
   if len(pred)!=len(qs):continue
   k=S.key(pred)
   if k in out:continue
   cost=3+sum(r[0] for r in rules);adds['multi_color']+=1;out[k]=dict(pred=[a.tolist() for a in pred],name=str(list(zip(cs,[r[1] for r in rules]))),cost=cost,votes=1,feat=dict(kind='multi_color',cost=cost,supports=len(gs)))
 return list(out.values()),dict(stats),dict(adds)
