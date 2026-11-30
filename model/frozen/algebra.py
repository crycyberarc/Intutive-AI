"""Discrete dimension algebra and learned object-relative spatial transformations."""
from itertools import product
from collections import Counter
import numpy as np
from scipy import ndimage as nd
import advanced as A,base as B,compose as C,structural as S

def counts(g,r):
 m=g.seed(r);n=int(m.sum());b=B.bbox(m);h,w=(0,0) if b is None else (b[0].stop-b[0].start,b[1].stop-b[1].start)
 return {'area':n,'height':h,'width':w,'components4':nd.label(m)[1],'components8':nd.label(m,np.ones((3,3),bool))[1],'holes':nd.label(nd.binary_fill_holes(m)&~m)[1],'rows':int(m.any(1).sum()),'cols':int(m.any(0).sum())}
def dim_bank(g):
 yield ('h',),g.h;yield ('w',),g.w;yield ('palette',),len(S.colors(g.x));yield ('palette_fg',),len(S.colors(g.x))-1
 for r in ('fg','rare','common')+tuple(S.colors(g.x)):
  for f,n in counts(g,r).items():yield (r,f),n
 for n in range(1,6):yield ('const',n),n
def dim(g,k):
 if k[0]=='const':return k[1]
 if k[0]=='h':return g.h
 if k[0]=='w':return g.w
 if k[0]=='palette':return len(S.colors(g.x))
 if k[0]=='palette_fg':return len(S.colors(g.x))-1
 return counts(g,k[0])[k[1]]
def translate(g,r,dy,dx,mode):
 m=g.seed(r);x=g.x;z=x.copy();a=A.shift(m,dy,dx);v=A.shift(x,dy,dx)
 if mode=='move':z[m]=g.bg
 if mode=='blank':z[:]=g.bg
 z[a]=v[a];return z

def solve(support,queries,oldrows):
 gs=[A.Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];qs=[A.Scene(q) for q in queries];g=gs[0];y=ys[0];out={S.key([S.arr(a) for a in r['pred']]):{k:v for k,v in r.items() if k!='correct'} for r in oldrows};stats=Counter();adds=Counter()
 def add(kind,name,ps,cost):
  if not all(A.valid(a) for a in ps):return
  k=S.key(ps)
  if k in out:return
  adds[kind]+=1;out[k]=dict(pred=[S.arr(a).tolist() for a in ps],name=str(name),cost=cost,votes=1,feat=dict(kind=kind,cost=cost,supports=len(gs)))
 def check(kind,name,fn,cost):
  stats[kind]+=1
  if all(B.eq(fn(t),v) for t,v in zip(gs,ys)):add(kind,name,[fn(t) for t in qs],cost)
 if len(set(y.ravel()))==1 and all(len(set(v.ravel()))==1 for v in ys):
  fits=[[],[]]
  for k,n in dim_bank(g):
   for mult,offset in product((1,2,3),(-1,0,1)):
    for ax in (0,1):
     if n*mult+offset!=y.shape[ax]:continue
     stats['dim_expression']+=1
     if all(dim(t,k)*mult+offset==v.shape[ax] for t,v in zip(gs,ys)):fits[ax].append((k,mult,offset))
  for d1,d2 in product(fits[0][:12],fits[1][:12]):
   for col in ('bg','rare','common')+tuple(S.colors(y)):
    def render(t):
     h,w=[dim(t,k)*m+o for k,m,o in (d1,d2)]
     if not 1<=h<=30 or not 1<=w<=30:return None
     c=col if isinstance(col,int) else t.bg if col=='bg' else S.dom(t.x[t.seed(col)]) if t.seed(col).any() else t.bg
     return np.full((h,w),c,np.int8)
    check('dimension_algebra',(d1,d2,col),render,6.)
 if all(t.x.shape==v.shape for t,v in zip(gs,ys)):
  for r in ('fg','rare','common')+tuple(S.colors(g.x)):
   for dy,dx in A.DIR:
    for step,mode in product(range(1,7),('move','stamp','blank')):
     check('spatial_transport',(r,dy,dx,step,mode),lambda t:translate(t,r,dy*step,dx*step,mode),5.5+.1*step)
 # Output crops expressed relative to abstract bounding boxes rather than absolute positions.
 for p in [('colors',1,0),('fg',1,0),('fg',2,0),('color_groups',1,0)]:
  for sel in [('all','all')]+[(f,d) for f,d in product(('area','height','width','density','holes','shape_freq','center'),('min','max'))]:
   def box(t):
    obs=t.objects(p);ix=t.select(p,sel)
    if not ix:return None
    return B.bbox(np.logical_or.reduce([obs[i] for i in ix]))
   b=box(g)
   if b is None:continue
   # infer dimensions first, then offset the box boundary by a small amount.
   for dy,dx,ey,ex in product(range(-2,3),repeat=4):
    h=b[0].stop-b[0].start+ey-dy;w=b[1].stop-b[1].start+ex-dx
    if (h,w) not in (y.shape,y.shape[::-1]):continue
    def crop(t):
     b=box(t)
     if b is None:return None
     a,c=b[0].start+dy,b[0].stop+ey;j,k=b[1].start+dx,b[1].stop+ex
     if not (0<=a<c<=t.h and 0<=j<k<=t.w):return None
     return t.x[a:c,j:k]
    v=crop(g)
    if v is None:continue
    for d in range(8):
     z=B.basic(v,d)
     if z.shape!=y.shape:continue
     stats['relative_crop']+=1
     # Fast reject any first-example palette inconsistency.
     if A.fit_palette([z],[y]) is None:continue
     xs=[z]+[None if (a:=crop(t)) is None else B.basic(a,d) for t in gs[1:]];lut=A.fit_palette(xs,ys)
     if lut is not None:add('relative_crop',(p,sel,(dy,dx,ey,ex),d,lut.tolist()),[None if (a:=crop(t)) is None else lut[B.basic(a,d)] for t in qs],6.+.2*sum(abs(a) for a in (dy,dx,ey,ex)))
 return list(out.values()),dict(stats),dict(adds)
