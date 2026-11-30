"""Sparse Boolean rule induction over typed spatial/object features; no query answers."""
from collections import Counter
from itertools import combinations
import numpy as np
from scipy import ndimage as nd
import base as B,structural as S,advanced as A,induction as I
from morphisms import objects

def features(g):
 x=g.x;h,w=x.shape;rr,cc=np.indices(x.shape);bg=g.bg;d={}
 def put(k,a):d[k]=np.broadcast_to(a,x.shape).astype(np.float32).ravel()
 put('color',x);put('background',x==bg);put('frequency',g.count[x]);put('freq_rank',np.argsort(np.argsort(-g.count,kind='stable'),kind='stable')[x]);
 for n,a in [('r',rr),('c',cc),('rrev',h-1-rr),('crev',w-1-cc),('rp',rr%2),('cp',cc%2),('sp',(rr+cc)%2),('diag',abs(rr-cc)),('anti',abs(rr+cc-w+1)),('edge',np.minimum(np.minimum(rr,h-1-rr),np.minimum(cc,w-1-cc)))]:put(n,a)
 # Neighborhood relations, including distances and visibility to nonbackground roles.
 pad=np.pad(x,3,constant_values=10)
 for dy,dx in [(a,b) for a,b in A.DIR]+[(a*2,b*2) for a,b in A.DIR]:
  v=pad[3+dy:3+dy+h,3+dx:3+dx+w];put(('neighbor',dy,dx),v);put(('same',dy,dx),v==x)
 for r in ('fg','rare','common',*range(10)):
  m=g.seed(r)
  put((r,'seed'),m);put((r,'rowcount'),m.sum(1)[:,None]);put((r,'colcount'),m.sum(0)[None,:])
  if m.any():
   put((r,'dist'),nd.distance_transform_cdt(~m,metric='taxicab'));put((r,'cheb'),nd.distance_transform_cdt(~m,metric='chessboard'))
   for ax in (0,1):
    a=np.maximum.accumulate(m,axis=ax);b=np.flip(np.maximum.accumulate(np.flip(m,axis=ax),axis=ax),axis=ax)
    put((r,'forward',ax),a);put((r,'backward',ax),b);put((r,'between',ax),a&b)
   put((r,'hole'),nd.binary_fill_holes(m)&~m);put((r,'depth'),nd.distance_transform_cdt(np.pad(m,1),metric='taxicab')[1:-1,1:-1])
  else:
   for f in ('dist','cheb'):put((r,f),99)
   for ax in (0,1):
    for f in ('forward','backward','between'):put((r,f,ax),False)
   for f in ('hole','depth'):put((r,f),0)
 for p in I.PARTS[:5]:
  obs=objects(g,p);pr=g.properties(p)
  for mode in ('mask','bbox'):
   fs={k:np.full(x.shape,-1.,np.float32) for k in ('area','height','width','holes','shape_freq','color_freq','degree','row_degree','col_degree','color_count','area_rank','width_rank','height_rank','area_max','area_min','top','left','bottom','right','edge','depth','hole','sym_h','sym_v','center_dy','center_dx')}
   for i,(m,b,a,c) in enumerate(obs):
    u,U,j,J=b;mask=m[b[0]:b[1],b[2]:b[3]] if mode=='mask' else np.ones(a.shape,bool);r,s=np.indices(a.shape);fg=a!=bg
    vals={k:pr[k][i] for k in ('area','height','width','holes','shape_freq','color_freq','degree','row_degree','col_degree','color_count','sym_h','sym_v')}
    for k in ('area','width','height'):vals[k+'_rank']=np.sum(pr[k]<pr[k][i])
    vals.update(area_max=pr['area'][i]==pr['area'].max(),area_min=pr['area'][i]==pr['area'].min(),top=r,left=s,bottom=a.shape[0]-1-r,right=a.shape[1]-1-s,edge=np.minimum(np.minimum(r,a.shape[0]-1-r),np.minimum(s,a.shape[1]-1-s)),depth=nd.distance_transform_cdt(np.pad(fg,1),metric='taxicab')[1:-1,1:-1],hole=nd.binary_fill_holes(fg)&~fg,center_dy=abs(r-(a.shape[0]-1)/2),center_dx=abs(s-(a.shape[1]-1)/2))
    for k,v in vals.items():fs[k][u:U,j:J][mask]=np.broadcast_to(v,a.shape)[mask]
   for k,v in fs.items():put((p,mode,k),v)
 return d

def bits(a):return int.from_bytes(np.packbits(a,bitorder='little').tobytes(),'little')
def evaluate(f,a):
 k,op,t=a;x=f[k];return x==t if op=='eq' else x>=t if op=='ge' else x<=t

def candidate_atoms(F,positive,negative,stats):
 P=positive.bit_count();out={}
 for key,v in F.items():
  u=np.unique(v);u=u[np.isfinite(u)];
  if len(u)>32: u=np.unique(np.quantile(u,np.linspace(0,1,17),method='nearest'))
  for op in ('eq','ge','le') if len(u)>2 else ('eq',):
   for t in u:
    a=(key,op,float(t));m=bits(evaluate(F,a));p=m&positive;n=m&negative
    if p==0:continue
    stats['logical_atom']+=1
    # preserve different semantic operators when tied; cap near-duplicate support patterns.
    k=p,n
    if k not in out:out[k]=(p,n,(a,))
 return list(out.values())

def synthesize(F,pos,neg,demo_bits,stats):
 atoms=candidate_atoms(F,pos,neg,stats);P=pos.bit_count();
 def multi(p):return sum(bool(p&d) for d in demo_bits)>=2
 # Atoms and conjunctions that never contradict the demonstrated outputs.
 pure={}
 def add(p,n,rule):
  if p and not n and multi(p) and (p not in pure or len(rule)<len(pure[p])):pure[p]=rule
 for p,n,r in atoms:add(p,n,r)
 # Diversity: rank by precision and weighted coverage, with one representative per positive coverage per regime.
 def score(a,alpha):
  p,n,_=a;u=p.bit_count();v=n.bit_count();return u/(1+alpha*v)**.65
 pool={}
 for alpha in (.05,.3,1.,4.):
  for a in sorted(atoms,key=lambda a:score(a,alpha),reverse=True)[:85]:pool[(a[0],a[1])]=a
 pool=list(pool.values());pairs={}
 for i,(p,n,r) in enumerate(pool):
  for q,m,s in pool[i+1:]:
   p2=p&q
   if not p2 or not multi(p2):continue
   n2=n&m;stats['logical_conjunction']+=1;add(p2,n2,r+s)
   if n2 and (p2,n2) not in pairs:pairs[p2,n2]=(p2,n2,r+s)
 # Three literal rules, bounded by coverage and purity.
 for p,n,r in sorted(pairs.values(),key=lambda a:score(a,1),reverse=True)[:70]:
  for q,m,s in pool[:160]:
   pp=p&q
   if not pp or n&m or not multi(pp):continue
   stats['logical_conjunction']+=1;add(pp,0,r+s)
 if not pure:return None
 # Select a compact disjunction of conjunctions.
 rest=pos;chosen=[]
 while rest and len(chosen)<5:
  p,r=max(pure.items(),key=lambda a:(a[0]&rest).bit_count()/(1+.6*len(a[1])))
  if not (p&rest):break
  chosen.append(r);rest&=~p
 if rest or sum(map(len,chosen))>12:return None
 return chosen

def solve(support,queries,oldrows,stage='logic'):
 gs=[A.Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];qs=[A.Scene(q) for q in queries];out={S.key([S.arr(a) for a in r['pred']]):{k:v for k,v in r.items() if k!='correct'} for r in oldrows};stats=Counter();adds=Counter()
 if len(gs)<2 or not all(t.x.shape==v.shape for t,v in zip(gs,ys)):return list(out.values()),{},{}
 x=np.concatenate([t.x.ravel() for t in gs]);y=np.concatenate([v.ravel() for v in ys]);changed=x!=y
 if not changed.any():return list(out.values()),{},{}
 ff=[features(g) for g in gs];F={k:np.concatenate([f[k] for f in ff]) for k in ff[0]};demo_bits=[];off=0
 for g in gs:demo_bits.append(((1<<g.x.size)-1)<<off);off+=g.x.size
 rules=[]
 for c in np.unique(y[changed]):
  p=bits(changed&(y==c));n=bits(y!=c)
  r=synthesize(F,p,n,demo_bits,stats)
  if r is None:return list(out.values()),dict(stats),{}
  rules.append((int(c),r))
 def render(g,f):
  z=g.x.ravel().copy();written=np.zeros(z.shape,bool)
  for c,clauses in rules:
   for atoms in clauses:
    m=np.logical_and.reduce([evaluate(f,a) for a in atoms]);
    if np.any(written&m&(z!=c)):return None
    z[m]=c;written|=m
  return z.reshape(g.x.shape)
 if not all(B.eq(render(g,f),v) for g,f,v in zip(gs,ff,ys)):return list(out.values()),dict(stats),{}
 ps=[render(g,features(g)) for g in qs]
 if all(A.valid(a) for a in ps):
  k=S.key(ps)
  if k not in out:
   cost=7.5+.25*sum(len(a) for c,r in rules for a in r);adds['sparse_logic']=1;out[k]=dict(pred=[p.tolist() for p in ps],name=str(rules),cost=cost,votes=1,feat=dict(kind='sparse_logic',cost=cost,supports=len(gs)))
 return list(out.values()),dict(stats),dict(adds)
