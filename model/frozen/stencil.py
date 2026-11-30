"""Induce local object-centered rewrite rules with held-out demonstration checks."""
from itertools import product
from collections import Counter
import numpy as np
from scipy import ndimage as nd
import base as B, structural as S, advanced as A, general as G
from morphisms import objects
PARTS=G.PARTS+tuple(('fg',k,1) for k in (1,2))
def canon(a,bg):
 lut={bg:0};out=np.empty_like(a)
 for i,c in enumerate(a.ravel()):
  c=int(c);out.flat[i]=lut.setdefault(c,len(lut))
 return out,tuple(lut.keys())
def descriptor(g,o,kind):
 m,b,a,c=o
 if kind=='shape':return a.shape,(a!=g.bg).tobytes()
 if kind=='exact':return a.shape,a.tobytes()
 if kind=='canonical':return a.shape,canon(a,g.bg)[0].tobytes()
 if kind=='size':return a.shape,int(m.sum())
 if kind=='color':return c,a.shape
 if kind=='shape_rank':return a.shape,(a!=g.bg).tobytes(),c
 raise ValueError(kind)
def samples(g,y,p,kind,metric,anchor,encoding):
 obs=objects(g,p)
 if not 1<=len(obs)<=40:return None
 x=g.x;changes=np.argwhere(x!=y);pts=[];dists=[]
 for m,b,a,c in obs:
  u,U,j,J=b;cy,cx=((u+U-1)//2,(j+J-1)//2) if anchor=='center' else (u,j);pts.append((cy,cx))
  if metric=='box':d=np.maximum(np.maximum(u-changes[:,0],changes[:,0]-U+1),0)+np.maximum(np.maximum(j-changes[:,1],changes[:,1]-J+1),0)
  elif metric=='center':d=np.abs(changes-np.array([(u+U-1)/2,(j+J-1)/2])).sum(1)
  else:d=nd.distance_transform_cdt(~m,metric='taxicab')[tuple(changes.T)]
  dists.append(d)
 owners=np.argmin(np.stack(dists),axis=0) if len(changes) else np.array([],int);res=[]
 for k,o in enumerate(obs):
  m,b,a,c=o;cy,cx=pts[k];patch=[];pal=canon(a,g.bg)[1]
  for i,j in changes[owners==k]:
   v=int(y[i,j]);code=v
   if encoding=='relative':
    if v==g.bg:code=-1
    elif v==c:code=-2
    elif v in pal:code=-10-pal.index(v)
   patch.append((int(i-cy),int(j-cx),int(code)))
  res.append((descriptor(g,o,kind),tuple(patch)))
 return res

def fit(data,indices):
 tab={};seen={}
 for i in indices:
  for key,patch in data[i]:
   if key in tab and tab[key]!=patch:return None
   tab[key]=patch;seen.setdefault(key,set()).add(i)
 if len(tab)>24 or sum(map(len,tab.values()))>180:return None
 return tab,seen

def render(g,p,kind,anchor,encoding,table):
 obs=objects(g,p)
 if not 1<=len(obs)<=40:return None
 z=g.x.copy();written={}
 for o in obs:
  m,b,a,c=o;u,U,j,J=b;cy,cx=((u+U-1)//2,(j+J-1)//2) if anchor=='center' else (u,j);pal=canon(a,g.bg)[1]
  for dy,dx,v in table.get(descriptor(g,o,kind),()):
   yy,xx=cy+dy,cx+dx
   if not 0<=yy<g.h or not 0<=xx<g.w:continue
   if encoding=='relative' and v<0:
    if v==-1:v=g.bg
    elif v==-2:v=c
    elif -10-v<len(pal):v=pal[-10-v]
    else:return None
   if (yy,xx) in written and written[yy,xx]!=v:return None
   written[yy,xx]=v;z[yy,xx]=v
 return z

def object_context(g,p):
 obs=objects(g,p);pr=g.properties(p);out=[]
 if not obs:return []
 for i,o in enumerate(obs):
  m,b,a,c=o;u,U,j,J=b
  d={f:float(pr[f][i]) for f in ('area','width','height','density','holes','shape_freq','color_freq','degree','row_degree','col_degree','color_count')}
  for f in tuple(d):
   v=pr[f];d[f+'_rank']=int(np.sum(v<d[f]));d[f+'_max']=int(d[f]==v.max());d[f+'_min']=int(d[f]==v.min())
  d.update(color=c,area_parity=int(m.sum())%2,aspect=int(np.sign(a.shape[0]-a.shape[1])))
  out.append(d)
 return out

def contextual_paint(g,p,op,features,table):
 from induction import local_masks
 obs=objects(g,p);z=g.x.copy();masks=local_masks(g,p)
 for i,(m,b,a,c) in enumerate(obs):
  u,U,j,J=b;d=object_context_cached(g,p)[i];k=tuple(d[f] for f in features);v=table.get(k,-1)
  if v==-1:continue
  if v==-2:v=c
  if v==-3:v=g.bg
  z[u:U,j:J][masks[i][op]]=v
 return z

def object_context_cached(g,p):
 k=('obj_context',p)
 if k not in g.cache:g.cache[k]=object_context(g,p)
 return g.cache[k]

def paint_examples(g,y,p,op,encoding):
 from induction import local_masks
 obs=objects(g,p);ms=local_masks(g,p);ds=object_context_cached(g,p);covered=np.zeros_like(g.x,bool);data=[]
 for i,(m,b,a,c) in enumerate(obs):
  u,U,j,J=b;mask=ms[i][op];v=y[u:U,j:J][mask];x=g.x[u:U,j:J][mask]
  if not len(v):continue
  if np.array_equal(v,x):code=-1
  elif len(np.unique(v))==1:
   code=int(v[0]);code=-2 if encoding=='relative' and code==c else -3 if encoding=='relative' and code==g.bg else code
  else:return None
  covered[u:U,j:J]|=mask;data.append((ds[i],code))
 if np.any((g.x!=y)&~covered):return None
 return data

def solve(support,queries,oldrows,stage='all'):
 gs=[A.Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];qs=[A.Scene(q) for q in queries];g=gs[0];out={S.key([S.arr(a) for a in r['pred']]):{k:v for k,v in r.items() if k!='correct'} for r in oldrows};stats=Counter();adds=Counter()
 def add(kind,name,ps,cost):
  if not all(A.valid(a) for a in ps):return
  key=S.key(ps)
  if key in out:return
  adds[kind]+=1;out[key]=dict(pred=[S.arr(a).tolist() for a in ps],name=str(name),cost=cost,votes=1,feat=dict(kind=kind,cost=cost,supports=len(gs)))
 if len(gs)<2 or not all(t.x.shape==v.shape for t,v in zip(gs,ys)):return list(out.values()),dict(stats),dict(adds)
 if stage in ('stencil','all'):
  for p in PARTS:
   if not 1<=len(objects(g,p))<=40:continue
   for kind,metric,anchor,enc in product(('shape','exact','canonical','size','color'),('box','center','mask'),('corner','center'),('relative','literal')):
    stats['object_stencil']+=1;data=[samples(t,v,p,kind,metric,anchor,enc) for t,v in zip(gs,ys)]
    if any(d is None for d in data):continue
    fitted=fit(data,range(len(gs)))
    if fitted is None:continue
    table,seen=fitted
    if any(len(seen[k])<2 for k,v in table.items() if v):continue
    if not all(B.eq(render(t,p,kind,anchor,enc,table),v) for t,v in zip(gs,ys)):continue
    add('object_stencil',(p,kind,metric,anchor,enc,len(table)),[render(t,p,kind,anchor,enc,table) for t in qs],7.8+.03*sum(map(len,table.values()))+.1*len(table))
 if stage in ('context','all'):
  from induction import local_masks
  from itertools import combinations
  for p in PARTS:
   if not 1<=len(objects(g,p))<=40:continue
   for op,enc in product(local_masks(g,p)[0],('relative','literal')):
    data=[paint_examples(t,v,p,op,enc) for t,v in zip(gs,ys)]
    if any(d is None or not d for d in data):continue
    features=list(data[0][0][0]);core=[f for f in features if not f.endswith(('_rank','_min','_max'))]
    for fs in [(f,) for f in features]+list(combinations(core,2)):
     stats['contextual_paint']+=1;table={};seen={};ok=True
     for i,d in enumerate(data):
      for props,c in d:
       k=tuple(props[f] for f in fs)
       if k in table and table[k]!=c:ok=False;break
       table[k]=c;seen.setdefault(k,set()).add(i)
      if not ok:break
     if not ok or len(table)>15 or any(len(seen[k])<2 for k,v in table.items() if v!=-1):continue
     if not all(B.eq(contextual_paint(t,p,op,fs,table),v) for t,v in zip(gs,ys)):continue
     add('contextual_paint',(p,op,enc,fs,table),[contextual_paint(t,p,op,fs,table) for t in qs],7.2+.3*len(fs)+.07*len(table))
 return list(out.values()),dict(stats),dict(adds)
