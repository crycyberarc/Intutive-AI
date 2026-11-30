"""Budgeted depth-three grid morphism discovery. All beam scores use demonstrations only."""
from itertools import product
from collections import Counter
import numpy as np
from scipy import ndimage as nd
import base as B, structural as S, advanced as A, learned as L

def operators(g):
 yield from A.grid_ops(g)
 for r in ('fg','rare','common')+tuple(S.colors(g.x)):
  for m in ('keep','delete','binary','fill','boundary','holes','bbox'):
   yield ('maskop',r,m)
 for ax,k in product((0,1),(-1,1)):
  yield ('pad',ax,k);yield ('trim',ax,k)
 for p in (('colors',1,0),('fg',1,0),('fg',2,0)):
  if not 1<len(g.objects(p))<=20:continue
  for axis,order,style in product((0,1),('top','left','area','color'),('start','end','center')):
   yield ('pack',p,axis,order,style)

def apply(g,op):
 kind,*a=op;x=g.x;bg=g.bg
 if kind=='maskop':
  r,m=a;z=g.seed(r)
  if not z.any():return None
  if m=='keep':return np.where(z,x,bg)
  if m=='delete':return np.where(z,bg,x)
  if m=='binary':return z.astype(np.int8)
  col=S.dom(x[z]);
  if m=='fill':z=nd.binary_fill_holes(z)
  elif m=='boundary':z=z&~nd.binary_erosion(z)
  elif m=='holes':z=nd.binary_fill_holes(z)&~z
  elif m=='bbox':b=B.bbox(z);z=np.zeros_like(z);z[b]=1
  return np.where(z,col,bg)
 if kind in ('pad','trim'):
  ax,k=a
  if kind=='trim':
   if x.shape[ax]<=1:return None
   sl=[slice(None),slice(None)];sl[ax]=slice(1,None) if k<0 else slice(None,-1);return x[tuple(sl)]
  pads=[(0,0),(0,0)];pads[ax]=(1,0) if k<0 else (0,1);return np.pad(x,pads,constant_values=bg)
 if kind=='pack':
  p,ax,order,style=a;obs=g.objects(p)
  if not 1<len(obs)<=20:return None
  scores=[S.dom(x[m]) for m in obs] if order=='color' else g.properties(p)[order];patches=[np.where(obs[i],x,bg)[B.bbox(obs[i])] for i in np.argsort(scores,kind='stable')]
  if ax==0:patches=[q.T for q in patches]
  H,W=max(q.shape[0] for q in patches),sum(q.shape[1] for q in patches)
  if max(H,W)>30:return None
  z=np.full((H,W),bg,np.int8);j=0
  for q in patches:
   d=H-q.shape[0];i=0 if style=='start' else d if style=='end' else d//2;z[i:i+q.shape[0],j:j+q.shape[1]]=q;j+=q.shape[1]
  return z if ax==1 else z.T
 return A.apply(g,op)

def loss(x,y):
 h,w=x.shape;H,W=y.shape
 if x.shape!=y.shape:return 1.+(abs(h-H)+abs(w-W))/max(1,H+W)+.05*abs(np.log(x.size/y.size))
 counts=np.bincount(x.ravel()*10+y.ravel() if False else x.ravel().astype(int)*10+y.ravel(),minlength=100).reshape(10,10)
 return 1-counts.max(1).sum()/y.size

def execute(x,ops):
 for op in ops:
  x=apply(A.Scene(x),op)
  if not A.valid(x):return None
 return x

def solve(support,queries,oldrows,stage='all'):
 gs=[A.Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];g=gs[0];y=ys[0];out={S.key([S.arr(a) for a in r['pred']]):{k:v for k,v in r.items() if k!='correct'} for r in oldrows};stats=Counter();adds=Counter()
 # Gate on existence of a verified non-fallback program, not its query correctness.
 if any(r['name']!='fallback' for r in oldrows):return list(out.values()),{},{}
 seen={S.key([g.x])};beam=[(loss(g.x,y),(),g.x)]
 for depth in range(1,4):
  bank=[]
  for _,ops,a in beam:
   t=A.Scene(a)
   for op in operators(t):
    stats['program_expansions']+=1
    z=apply(t,op)
    if z is None or z.ndim!=2 or not z.size or max(z.shape)>30 or z.min()<0 or z.max()>9:continue
    z=S.arr(z);path=ops+(op,);err=loss(z,y)
    if err==0:
     stats['first_demo_exact']+=1;xs=[z]+[execute(t.x,path) for t in gs[1:]];lut=A.fit_palette(xs,ys)
     if lut is not None:
      ps=[execute(S.arr(q),path) for q in queries]
      if all(A.valid(p) for p in ps):
       ps=[lut[p] for p in ps];key=S.key(ps)
       if key not in out:
        cost=5.8+1.0*depth+.12*np.count_nonzero(lut!=np.arange(10));adds['recursive_program']+=1;out[key]=dict(pred=[p.tolist() for p in ps],name=str((path,lut.tolist())),cost=cost,votes=1,feat=dict(kind='recursive_program',cost=cost,supports=len(gs)))
    if depth==3:continue
    key=S.key([z])
    if key in seen:continue
    seen.add(key);bank.append((err,path,z))
  # Evaluate promising intermediate states on all support inputs; prefer diverse shapes.
  if depth<3:
   candidates=sorted(bank,key=lambda r:r[0])[:32];rank=[]
   for err,path,z in candidates:
    xs=[execute(t.x,path) for t in gs[1:]]
    if any(a is None for a in xs):continue
    val=(err+sum(loss(a,b) for a,b in zip(xs,ys[1:])))/len(gs);rank.append((val,path,z))
   beam=sorted(rank,key=lambda r:r[0])[:6]
 return list(out.values()),dict(stats),dict(adds)
