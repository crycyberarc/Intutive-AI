"""v0.6: reusable object-local and event-driven transductions."""
from itertools import product
from collections import Counter
import numpy as np
from scipy import ndimage as nd
import base as B, structural as S, advanced as A, general as G
from morphisms import objects
PARTS=G.PARTS+tuple(('fg',k,1) for k in (1,2))
SELS=[('all','all')]+[(f,d) for f,d in product(('area','height','width','density','holes','shape_freq','color_count'),('min','max'))]
def rc(g,r):
 m=g.seed(r);return S.dom(g.x[m]) if m.any() else g.bg

def local_masks(g,p):
 key=('local_masks',p)
 if key in g.cache:return g.cache[key]
 masks=[]
 for m,b,a,c in objects(g,p):
  h,w=a.shape;rr,cc=np.indices(a.shape);fg=a!=g.bg
  masks.append(dict(inside=(rr>0)&(rr<h-1)&(cc>0)&(cc<w-1),erode=nd.binary_erosion(fg),hole=nd.binary_fill_holes(fg)&~fg,box=np.ones(a.shape,bool),border=(rr==0)|(cc==0)|(rr==h-1)|(cc==w-1),center=(abs(rr-(h-1)/2)<=.5)&(abs(cc-(w-1)/2)<=.5),diagonal=rr==cc,antidiagonal=rr+cc==w-1,cross=(abs(rr-(h-1)/2)<=.5)|(abs(cc-(w-1)/2)<=.5),mask=fg,empty=~fg,corners=((rr==0)|(rr==h-1))&((cc==0)|(cc==w-1)),hstripe=rr%2==0,vstripe=cc%2==0,checker=(rr+cc)%2==0))
 g.cache[key]=masks;return masks

def local_patch(g,p,sel,op,paint):
 obs=objects(g,p);idx=g.select(p,sel)
 if not idx or len(obs)>40:return None
 z=g.x.copy();masks=local_masks(g,p); col=rc(g,paint) if paint in ('rare','common','bg') else paint
 for i in idx:
  m,b,a,c=obs[i];y,Y,x,X=b;z[y:Y,x:X][masks[i][op]]=c if paint=='object' else col
 return z

def line_automaton(g,axis,reverse,seed,trigger,shift,action):
 x=g.x.T if axis else g.x;x=x[::-1] if reverse else x
 bg=g.bg;seed=rc(g,seed);tr=rc(g,trigger);z=x.copy();h,w=x.shape
 idx=np.flatnonzero(np.any(x==seed,axis=1))
 if not len(idx):return None
 pattern=x[idx[0]]==seed
 for i in range(idx[0]+1,h):
  if np.any(x[i]==tr):
   if action=='shift':pattern=np.roll(pattern,shift)
   elif action=='mirror':pattern=pattern[::-1]
   elif action=='toggle':pattern=~pattern
   elif action=='reset':pattern=x[i]==seed
  if action=='drift':pattern=np.roll(pattern,shift)
  z[i,pattern&(x[i]==bg)]=seed
 if reverse:z=z[::-1]
 return z.T if axis else z

def template_stamp(g,p,selector,anchors,orient,align,mode,style):
 obs=objects(g,p);ix=g.select(p,selector);dst=objects(g,anchors)
 if len(ix)!=1 or not 1<=len(dst)<=25:return None
 m,b,a,c=obs[ix[0]];z=g.x.copy() if mode!='blank' else np.full_like(g.x,g.bg)
 if mode=='erase':z[m]=g.bg
 a=B.basic(a,orient)
 for n,e,v,d in dst:
  if (m&n).any():continue
  t=a;H,W=t.shape;u,U,j,J=e;dy,dx=align
  yy=(u+U-H)//2 if dy==0 else u-H if dy==-1 else U;xx=(j+J-W)//2 if dx==0 else j-W if dx==-1 else J
  if style=='target':t=np.where(t!=g.bg,d,g.bg)
  elif style=='remove_anchor':z[n]=g.bg
  S.place(z,t,yy,xx,g.bg)
 return z

def region_aggregate(g,p,order,mode,axis,align,gap):
 obs=objects(g,p)
 if not 1<=len(obs)<=30:return None
 props=g.properties(p);v=[a[3] for a in obs] if order=='color' else props[order.lstrip('-')];idx=np.argsort(v,kind='stable');idx=idx[::-1] if order.startswith('-') else idx
 tiles=[]
 for i in idx:
  m,b,a,c=obs[i]
  if mode=='raw':t=g.x[b[0]:b[1],b[2]:b[3]]
  elif mode=='mask':t=a
  elif mode=='transpose':t=a.T
  elif mode=='area':t=np.full((1,int(m.sum())),c,np.int8)
  elif mode=='count':t=np.full((1,1),c,np.int8)
  elif mode=='height':t=np.full((1,a.shape[0]),c,np.int8)
  elif mode=='width':t=np.full((1,a.shape[1]),c,np.int8)
  if axis==0:t=t.T
  tiles.append(t)
 H=max(t.shape[0] for t in tiles);W=sum(t.shape[1] for t in tiles)+gap*(len(tiles)-1)
 if max(H,W)>30:return None
 z=np.full((H,W),g.bg,np.int8);j=0
 for t in tiles:
  y=0 if align==0 else (H-t.shape[0])//2 if align==1 else H-t.shape[0];z[y:y+t.shape[0],j:j+t.shape[1]]=t;j+=t.shape[1]+gap
 return z if axis else z.T

def solve(support,queries,oldrows,stage='all'):
 gs=[A.Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];qs=[A.Scene(q) for q in queries];g=gs[0];y=ys[0];out={S.key([S.arr(a) for a in r['pred']]):{k:v for k,v in r.items() if k!='correct'} for r in oldrows};stats=Counter();adds=Counter()
 def add(kind,name,ps,cost):
  if not all(A.valid(a) for a in ps):return
  key=S.key(ps)
  if key in out:return
  adds[kind]+=1;out[key]=dict(pred=[S.arr(a).tolist() for a in ps],name=str(name),cost=cost,votes=1,feat=dict(kind=kind,cost=cost,supports=len(gs)))
 def check(kind,name,fn,cost,palette=False):
  stats[kind]+=1;a=fn(g)
  if a is None or a.shape!=y.shape:return
  if not palette:
   if B.eq(a,y) and all(B.eq(fn(t),v) for t,v in zip(gs[1:],ys[1:])):add(kind,name,[fn(t) for t in qs],cost)
  elif A.fit_palette([a],[y]) is not None:
   lut=A.fit_palette([a]+[fn(t) for t in gs[1:]],ys)
   if lut is not None:
    ps=[fn(t) for t in qs]
    if all(A.valid(a) for a in ps):add(kind,(name,lut.tolist()),[lut[a] for a in ps],cost+.2*np.count_nonzero(lut!=np.arange(10)))
 same=all(t.x.shape==v.shape for t,v in zip(gs,ys));roles=('rare','common')+tuple(c for c in S.colors(g.x) if c!=g.bg)
 if stage in ('local','all') and same:
  for p in PARTS:
   if not 1<=len(g.objects(p))<=25:continue
   for sel,op,col in product(SELS,local_masks(g,p)[0],('object','rare','common')+tuple(S.colors(y))):
    check('object_local_patch',(p,sel,op,col),lambda t:local_patch(t,p,sel,op,col),6.4+.5*(sel[0]!='all'))
  for ax,rev,seed,tr,sh,act in product((0,1),(0,1),roles,roles,(-2,-1,1,2),('shift','mirror','toggle','drift')):
   if rc(g,seed)==rc(g,tr):continue
   check('event_automaton',(ax,rev,seed,tr,sh,act),lambda t:line_automaton(t,ax,rev,seed,tr,sh,act),7.)
 if stage in ('aggregate','all') and not same:
  for p in PARTS+tuple((r,1,0) for r in roles):
   if not 1<=len(g.objects(p))<=30:continue
   for order,mode,ax,align,gap in product(('top','left','area','-area','height','-height','width','-width','color'),('raw','mask','transpose','area','count','height','width'),(0,1),(0,1,2),(0,1)):
    check('region_aggregate',(p,order,mode,ax,align,gap),lambda t:region_aggregate(t,p,order,mode,ax,align,gap),6.8,palette=True)
 if stage in ('template','all') and same:
  parts=PARTS[:5]+tuple((r,1,0) for r in roles)
  for p,q in product(parts,repeat=2):
   if not 1<=len(g.objects(p))<=20 or not 1<=len(g.objects(q))<=15:continue
   seen=set()
   for sel in SELS:
    ix=g.select(p,sel)
    if len(ix)!=1 or ix[0] in seen:continue
    seen.add(ix[0])
    for orient,align,mode,sty in product(range(8),((0,0),(-1,0),(1,0),(0,-1),(0,1)),('keep','erase'),('original','target','remove_anchor')):
     check('template_stamp',(p,q,sel,orient,align,mode,sty),lambda t:template_stamp(t,p,sel,q,orient,align,mode,sty),8.2)
 return list(out.values()),dict(stats),dict(adds)
