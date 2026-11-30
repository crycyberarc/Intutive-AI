"""Generalized symbolic substitution, object-to-object frame maps, and regional routing."""
from itertools import product
from collections import Counter
import numpy as np
import base as B,compose as C,structural as S,advanced as A
from general import PARTS, signature

def objects(g,p):
 k=('frame_objects',p)
 if k not in g.cache:
  obs=[]
  for m in g.objects(p):
   a=B.bbox(m);b=(a[0].start,a[0].stop,a[1].start,a[1].stop);obs.append((m,b,np.where(m,g.x,g.bg)[a],S.dom(g.x[m])))
  g.cache[k]=obs
 return g.cache[k]
def pairing(g,p,q,relation):
 k=('pair',p,q,relation)
 if k in g.cache:return g.cache[k]
 src=objects(g,p);dst=objects(g,q);pairs=[]
 if not 1<=len(src)<=16 or not 1<=len(dst)<=16:return []
 for m,b,a,c in src:
  y,x=(b[0]+b[1]-1)/2,(b[2]+b[3]-1)/2
  def score(t):
   n,e,v,d=t;dy=(e[0]+e[1]-1)/2-y;dx=(e[2]+e[3]-1)/2-x
   if relation=='nearest':return abs(dy)+abs(dx)
   if relation=='row':return 100*abs(dy)+abs(dx)
   if relation=='col':return 100*abs(dx)+abs(dy)
   if relation=='largest':return -int(n.sum())
   if relation=='same_shape':return 100*(signature(a,g.bg,'orbit')!=signature(v,g.bg,'orbit'))+abs(dy)+abs(dx)
   return 100*(c!=d)+abs(dy)+abs(dx)
  choices=[t for t in dst if not (t[0]&m).any()]
  if choices:pairs.append(((m,b,a,c),min(choices,key=score)))
 g.cache[k]=pairs;return pairs

def render(g,p,q,relation,orient,scale,align,mode,paint):
 pairs=pairing(g,p,q,relation)
 if not pairs:return None
 bg=g.bg;z=g.x.copy() if mode!='blank' else np.full_like(g.x,bg)
 if mode=='move':
  for (m,b,a,c),_ in pairs:z[m]=bg
 for (m,b,a,c),(n,e,v,d) in pairs:
  t=B.basic(a,orient);H,W=t.shape
  if scale=='fit':
   h,w=v.shape
   if h%H or w%W:return None
   t=np.repeat(np.repeat(t,h//H,0),w//W,1)
  elif scale=='2':t=np.repeat(np.repeat(t,2,0),2,1)
  if paint=='target':t=np.where(t!=bg,d,bg)
  H,W=t.shape;u,U,j,J=e
  yy,xx={'center':((u+U-H)//2,(j+J-W)//2),'topleft':(u,j),'above':(u-H,j),'below':(U,j),'left':(u,j-W),'right':(u,J),'bottomright':(U-H,J-W)}[align]
  S.place(z,t,yy,xx,bg)
 return z

def patch_classes(g,kind):
 x=g.x;h,w=x.shape
 if kind=='color':return x
 if kind=='fg':return (x!=g.bg).astype(int)
 if kind=='parity':return (np.indices(x.shape).sum(0)%2)*10+x
 if kind=='degree':
  n=sum((A.shift(x,dy,dx)==x)&A.shift(np.ones_like(x,bool),dy,dx) for dy,dx in A.DIR[:4]);return n*10+x
 if kind=='shape':
  n=nd_count(x,g.bg);return n
 return x

def nd_count(x,bg):
 from scipy import ndimage as nd
 a=np.zeros_like(x,dtype=int)
 for c in S.colors(x):
  lab,n=nd.label(x==c);sizes=np.bincount(lab.ravel());a[lab>0]=sizes[lab[lab>0]]*10+c
 return a

def solve(support,queries,oldrows,stage='all'):
 gs=[A.Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];qs=[A.Scene(q) for q in queries];g=gs[0];y=ys[0];out={S.key([S.arr(a) for a in r['pred']]):{k:v for k,v in r.items() if k!='correct'} for r in oldrows};stats=Counter();adds=Counter()
 def add(kind,name,ps,cost):
  if not all(A.valid(a) for a in ps):return
  key=S.key(ps)
  if key in out:return
  adds[kind]+=1;out[key]=dict(pred=[S.arr(a).tolist() for a in ps],name=str(name),cost=cost,votes=1,feat=dict(kind=kind,cost=cost,supports=len(gs)))
 def check(kind,name,fn,cost):
  stats[kind]+=1;a=fn(g)
  if not B.eq(a,y) or not all(B.eq(fn(t),v) for t,v in zip(gs[1:],ys[1:])):return
  add(kind,name,[fn(t) for t in qs],cost)
 if all(v.shape[0]%t.h==v.shape[1]%t.w==0 for t,v in zip(gs,ys)):
  ratios={(v.shape[0]//t.h,v.shape[1]//t.w) for t,v in zip(gs,ys)}
  if len(ratios)==1:
   H,W=next(iter(ratios))
   if H*W>1:
    for k in ('color','fg','parity','degree','shape'):
     stats['symbol_substitution']+=1;tab={};ok=True
     for t,v in zip(gs,ys):
      c=patch_classes(t,k)
      for i,j in np.ndindex(c.shape):
       key=int(c[i,j]);a=v[i*H:(i+1)*H,j*W:(j+1)*W]
       if key in tab and not B.eq(tab[key],a):ok=False;break
       tab[key]=a.copy()
      if not ok:break
     if not ok or len(tab)>12:continue
     def pred(t):
      c=patch_classes(t,k);z=np.full((t.h*H,t.w*W),t.bg,np.int8)
      for i,j in np.ndindex(c.shape):
       if int(c[i,j]) not in tab:return None
       z[i*H:(i+1)*H,j*W:(j+1)*W]=tab[int(c[i,j])]
      return z
     check('symbol_substitution',(k,(H,W),{k:v.tolist() for k,v in tab.items()}),pred,6.+.1*len(tab)+.03*H*W)
 if stage=='symbols':return list(out.values()),dict(stats),dict(adds)
 if not all(t.x.shape==v.shape for t,v in zip(gs,ys)):return list(out.values()),dict(stats),dict(adds)
 # Exact data-flow selection: color-defined or component-defined sources/targets.
 parts=PARTS[:4]+tuple((r,1,0) for r in S.colors(g.x) if r!=g.bg)
 for p,q in product(parts,repeat=2):
  if not 1<=len(objects(g,p))<=12 or not 1<=len(objects(g,q))<=12:continue
  for rel in ('nearest','row','col','largest','same_shape','same_color'):
   if not pairing(g,p,q,rel):continue
   # prune support-equivalent relations, not query-equivalent predictions
   for orient,scale,align,mode in product((0,),( 'id',),('center','topleft','above','below','left','right','bottomright'),('stamp','move','blank')):
    check('frame_transport',(p,q,rel,orient,scale,align,mode,'original'),lambda t:render(t,p,q,rel,orient,scale,align,mode,'original'),7.2)
 return list(out.values()),dict(stats),dict(adds)
