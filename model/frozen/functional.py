"""Sparse functional transduction: learned predicates gate structural color-valued maps."""
from collections import Counter
import numpy as np
from scipy import ndimage as nd
import base as B,structural as S,advanced as A,logic as L
from induction import rc

def generators(g):
 x=g.x;h,w=x.shape;bg=g.bg;fg=x!=bg;out={}
 def put(k,a):out[k]=np.broadcast_to(a,x.shape).astype(np.int8).ravel()
 for c in range(10):put(('literal',c),c)
 for r in ('bg','rare','common'):put(('role',r),rc(g,r))
 for dy,dx in A.DIR:
  for step in (1,2,3):
   q=np.full_like(x,10);u,U=max(0,dy*step),min(h,h+dy*step);j,J=max(0,dx*step),min(w,w+dx*step)
   if u<U and j<J:q[u:U,j:J]=x[u-dy*step:U-dy*step,j-dx*step:J-dx*step]
   put(('shift',dy,dx,step),q)
  # Nearest nonbackground value along a ray.
  z=np.full_like(x,10);seen=np.zeros(x.shape,bool)
  for step in range(1,max(h,w)):
   q=np.full_like(x,bg);u,U=max(0,dy*step),min(h,h+dy*step);j,J=max(0,dx*step),min(w,w+dx*step)
   if u>=U or j>=J:break
   q[u:U,j:J]=x[u-dy*step:U-dy*step,j-dx*step:J-dx*step];take=(~seen)&(q!=bg);z[take]=q[take];seen|=take
  put(('ray',dy,dx),z)
 for i,t in enumerate((x[:,::-1],x[::-1,:],x[::-1,::-1])):put(('reflection',i),t)
 if h==w:put(('transpose',),x.T)
 else:put(('transpose',),10)
 if fg.any():
  for metric in ('taxicab','chessboard'):
   q=nd.distance_transform_cdt(~fg,metric=metric,return_distances=False,return_indices=True);put(('nearest_fg',metric),x[tuple(q)])
 else:
  for metric in ('taxicab','chessboard'):put(('nearest_fg',metric),10)
 for ax in (0,1):
  a=x if ax==0 else x.T;rr=[];last=[];dom=[]
  for row in a:
   v=row[row!=bg];rr.append(v[0] if len(v) else 10);last.append(v[-1] if len(v) else 10);dom.append(S.dom(v) if len(v) else 10)
  for k,v in [('first',rr),('last',last),('dominant',dom)]:put((k,ax),np.array(v)[:,None] if ax==0 else np.array(v)[None,:])
 return out

def atom_pool(F,changed):
 out={}
 for key,v in F.items():
  u=np.unique(v)
  if len(u)>32:u=np.unique(np.quantile(u,np.linspace(0,1,17),method='nearest'))
  for op in ('eq','ge','le') if len(u)>2 else ('eq',):
   for t in u:
    a=(key,op,float(t));m=L.bits(L.evaluate(F,a));p=m&changed
    if p and m not in out:out[m]=(a,)
 return list(out.items())

def solve(support,queries,oldrows,stage='functional'):
 gs=[A.Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];qs=[A.Scene(q) for q in queries];out={S.key([S.arr(a) for a in r['pred']]):{k:v for k,v in r.items() if k!='correct'} for r in oldrows};stats=Counter();adds=Counter()
 if len(gs)<2 or not all(t.x.shape==v.shape for t,v in zip(gs,ys)):return list(out.values()),{},{}
 x=np.concatenate([t.x.ravel() for t in gs]);y=np.concatenate([v.ravel() for v in ys]);changed=x!=y
 if not changed.any():return list(out.values()),{},{}
 changed_bits=L.bits(changed);db=[];off=0
 for g in gs:db.append(((1<<g.x.size)-1)<<off);off+=g.x.size
 def multi(p):return sum(bool(p&d) for d in db)>=2
 gg=[generators(g) for g in gs];G={k:np.concatenate([f[k] for f in gg]) for k in gg[0]};ff=[L.features(g) for g in gs];F={k:np.concatenate([f[k] for f in ff]) for k in ff[0]};atoms=atom_pool(F,changed_bits);stats['functional_atoms']=len(atoms)
 gens=[];seen=set()
 for k,v in G.items():
  p=L.bits(changed&(v==y));n=L.bits(v!=y)
  if not multi(p) or (p,n) in seen:continue
  seen.add((p,n));gens.append((k,p,n))
 gens.sort(key=lambda a:-a[1].bit_count());pool=[a for a in gens if a[0][0]=='literal']+[a for a in gens if a[0][0]!='literal'][:16]
 clauses={}
 def add(k,p,n,r):
  if not p or n or not multi(p):return
  cost=1+.5*len(r)+.15*(k[0]=='literal')
  if p not in clauses or cost<clauses[p][0]:clauses[p]=(cost,k,r)
 for k,p,n in pool:
  if not n:add(k,p,n,())
  aa={}
  for m,r in atoms:
   pp=m&p;nn=m&n
   if not pp or not multi(pp):continue
   if (pp,nn) not in aa:aa[pp,nn]=r
   add(k,pp,nn,r)
  candidates=[(p,n,r) for (p,n),r in aa.items()];top={}
  for alpha in (.1,1.,4.):
   for a in sorted(candidates,key=lambda a:a[0].bit_count()/(1+alpha*a[1].bit_count())**.65,reverse=True)[:60]:top[a[:2]]=a
  top=list(top.values())
  for i,(p1,n1,r1) in enumerate(top):
   for p2,n2,r2 in top[i+1:]:
    pp=p1&p2;nn=n1&n2
    if pp and not nn:
     stats['functional_conjunctions']+=1;add(k,pp,nn,r1+r2)
  stats['functional_generators']+=1
 rest=changed_bits;rules=[]
 while rest and len(rules)<6 and clauses:
  p,(cost,k,r)=max(clauses.items(),key=lambda a:(a[0]&rest).bit_count()/a[1][0]);gain=p&rest
  if not gain:break
  rules.append((k,r));rest&=~p
 if rest or not rules or sum(len(r) for k,r in rules)>12:return list(out.values()),dict(stats),{}
 def render(g,fe,ge):
  z=g.x.ravel().copy();written=np.zeros(z.shape,bool)
  for k,r in rules:
   m=np.logical_and.reduce([L.evaluate(fe,a) for a in r]) if r else np.ones(z.shape,bool);v=ge[k]
   if np.any(m&(v>9)) or np.any(written&m&(z!=v)):return None
   z[m]=v[m];written|=m
  return z.reshape(g.x.shape)
 if not all(B.eq(render(g,f,v),t) for g,f,v,t in zip(gs,ff,gg,ys)):return list(out.values()),dict(stats),{}
 ps=[render(q,L.features(q),generators(q)) for q in qs]
 if all(A.valid(a) for a in ps):
  k=S.key(ps)
  if k not in out:
   cost=7.7+.25*sum(len(r) for _,r in rules)+.1*len(rules);adds['functional_rules']=1;out[k]=dict(pred=[p.tolist() for p in ps],name=str(rules),cost=cost,votes=1,feat=dict(kind='functional_rules',cost=cost,supports=len(gs)))
 return list(out.values()),dict(stats),dict(adds)
