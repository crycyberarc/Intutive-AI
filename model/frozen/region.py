"""Hierarchical region abstraction: grid partition, relational statistics, learned symbolic output."""
from itertools import product,combinations
from collections import Counter
import numpy as np
from scipy import ndimage as nd
import base as B, structural as S, advanced as A, general as G
from induction import rc

def split_axis(x,axis,spec):
 mode,k=spec;v=x if axis==0 else x.T;h=v.shape[0]
 if mode=='solid':
  m=np.all(v==v[:,:1],axis=1)&(v[:,0]==k);ix=np.flatnonzero(~m)
  return [(int(a[0]),int(a[-1]+1)) for a in np.split(ix,np.flatnonzero(np.diff(ix)>1)+1) if len(a)]
 if mode=='all':return [(0,h)]
 if mode=='equal':
  if h%k:return []
  n=h//k;return [(i*n,(i+1)*n) for i in range(k)]
 if mode=='sep':
  if (h+1)%k:return []
  n=(h+1)//k-1
  return [(i*(n+1),i*(n+1)+n) for i in range(k)] if n>0 else []
 if mode=='cell':
  if h%k:return []
  return [(i,i+k) for i in range(0,h,k)]
 return []

def partition(g,spec):
 key=('regions',spec)
 if key in g.cache:return g.cache[key]
 rr=split_axis(g.x,0,spec[0]);cc=split_axis(g.x,1,spec[1]);tiles=[g.x[u:U,v:V] for u,U in rr for v,V in cc]
 if not rr or not cc or len(tiles)>100:return None
 g.cache[key]=(rr,cc,tiles);return g.cache[key]

def grid_specs(g,y):
 out=[]
 for ax,n in enumerate(y.shape):
  s=[('equal',n),('sep',n)]+[('solid',c) for c in S.colors(g.x)]+[('cell',k) for k in range(1,7)]+[('all',0)]
  out.append([a for a in s if len(split_axis(g.x,ax,a))==n])
 return list(product(*out))

def properties(g,spec):
 k=('region_features',spec)
 if k in g.cache:return g.cache[k]
 p=partition(g,spec)
 if p is None:return None
 rr,cc,tiles=p;bg=g.bg;vals=[];shapes=[];palettes=[]
 for t in tiles:
  cnt=np.bincount(t.ravel(),minlength=10);cs=np.flatnonzero(cnt);fg=t!=bg;fp=np.flatnonzero(cnt*(np.arange(10)!=bg));col=int(fp[np.argmax(cnt[fp])]) if len(fp) else bg;rare=int(fp[np.argmin(cnt[fp])]) if len(fp) else bg
  shape=(t.shape,fg.tobytes());shapes.append(shape);palettes.append(tuple(cs));d={'fg':int(fg.sum()),'bg':int((~fg).sum()),'height':t.shape[0],'width':t.shape[1],'palette':len(cs),'dominant':int(cnt.argmax()),'fgcolor':col,'rarecolor':rare,'distinct_fg':len(fp),'components4':nd.label(fg)[1],'components8':nd.label(fg,np.ones((3,3),bool))[1],'holes':nd.label(nd.binary_fill_holes(fg)&~fg)[1],'sym_h':int(np.array_equal(t,t[:,::-1])),'sym_v':int(np.array_equal(t,t[::-1,:])),'rot180':int(np.array_equal(t,t[::-1,::-1])),'center':int(t[t.shape[0]//2,t.shape[1]//2]),'top_left':int(t[0,0]),'bottom_right':int(t[-1,-1]),'fgparity':int(fg.sum())%2}
  for c in range(10):d[('count',c)]=int(cnt[c]);d[('present',c)]=int(cnt[c]>0)
  vals.append(d)
 for i,d in enumerate(vals):
  d['shape_freq']=shapes.count(shapes[i]);d['palette_freq']=palettes.count(palettes[i]);d['row']=i//len(cc);d['col']=i%len(cc)
 for f in ('fg','distinct_fg','components4','components8','holes'):
  a=np.array([d[f] for d in vals]);
  for i,d in enumerate(vals):d[(f,'rank')]=int(np.sum(a<a[i]));d[(f,'min')]=int(a[i]==a.min());d[(f,'max')]=int(a[i]==a.max())
 result=(len(rr),len(cc),vals);g.cache[k]=result;return result

def solve(support,queries,oldrows,stage='region'):
 gs=[A.Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];qs=[A.Scene(q) for q in queries];g=gs[0];y=ys[0];out={S.key([S.arr(a) for a in r['pred']]):{k:v for k,v in r.items() if k!='correct'} for r in oldrows};stats=Counter();adds=Counter()
 def add(kind,name,ps,cost):
  if not all(A.valid(a) for a in ps):return
  key=S.key(ps)
  if key in out:return
  adds[kind]+=1;out[key]=dict(pred=[S.arr(a).tolist() for a in ps],name=str(name),cost=cost,votes=1,feat=dict(kind=kind,cost=cost,supports=len(gs)))
 if len(gs)<2:return list(out.values()),{},{}
 for spec in grid_specs(g,y):
  ds=[properties(t,spec) for t in gs]
  if any(d is None or d[:2]!=v.shape for d,v in zip(ds,ys)):continue
  dq=[properties(t,spec) for t in qs]
  if any(d is None for d in dq):continue
  fs=list(ds[0][2][0]);core=['fg','distinct_fg','components4','components8','holes','dominant','fgcolor','rarecolor','shape_freq','palette_freq','sym_h','sym_v','center','row','col']
  for ks in [(f,) for f in fs]+list(combinations(core,2)):
   stats['region_symbolic_rule']+=1;table={};seen={};ok=True
   for i,(d,v) in enumerate(zip(ds,ys)):
    for props,c in zip(d[2],v.ravel()):
     k=tuple(props[f] for f in ks);c=int(c)
     if k in table and table[k]!=c:ok=False;break
     table[k]=c;seen.setdefault(k,set()).add(i)
    if not ok:break
   if not ok or len(table)>12 or any(len(a)<2 for a in seen.values()):continue
   ps=[]
   for H,W,d in dq:
    k=[tuple(p[f] for f in ks) for p in d]
    if any(t not in table for t in k):break
    ps.append(np.array([table[t] for t in k],np.int8).reshape(H,W))
   if len(ps)==len(qs):add('region_symbolic_rule',(spec,ks,table),ps,6.5+.3*len(ks)+.07*len(table))
  # Learn a single numeric threshold on a region statistic, with colors fixed by support.
  for f in fs:
   a=np.array([p[f] for d in ds for p in d[2]]);b=np.concatenate([v.ravel() for v in ys]);u=np.unique(a)
   if len(u)<2 or len(np.unique(b))!=2:continue
   for th in u[1:]:
    stats['region_threshold']+=1;m=a>=th;v1=np.unique(b[m]);v0=np.unique(b[~m]);
    if len(v1)!=1 or len(v0)!=1:continue
    if any(not any(p[f]>=th for p in d[2]) or not any(p[f]<th for p in d[2]) for d in ds):continue
    ps=[np.array([v1[0] if p[f]>=th else v0[0] for p in d],np.int8).reshape(H,W) for H,W,d in dq]
    add('region_threshold',(spec,f,float(th),int(v0[0]),int(v1[0])),ps,6.8)
 return list(out.values()),dict(stats),dict(adds)
