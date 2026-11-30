"""FAM v0.5: region quotients, tensor morphisms and sparse relational rule composition."""
from itertools import product
from collections import Counter
import numpy as np
from scipy import ndimage as nd
import base as B, compose as C, structural as S, advanced as A
PARTS=(('colors',1,0),('colors',2,0),('fg',1,0),('fg',2,0),('color_groups',1,0),('fg',1,1))
def signature(a,bg,k):
 if k=='exact':return a.shape,a.tobytes()
 if k=='mask':return a.shape,(a!=bg).tobytes()
 if k=='palette':
  _,i=np.unique(a,return_index=True);cs=a.ravel()[np.sort(i)];lut=np.zeros(10,np.int8);lut[cs]=np.arange(len(cs));return a.shape,lut[a].tobytes()
 if k=='orbit':return min((B.basic(a!=bg,d).shape,B.basic(a!=bg,d).tobytes()) for d in range(8))
 return a.shape,tuple(sorted(np.unique(a,return_counts=True)[1]))
def regions(g,spec):
 mode,*p=spec
 if mode=='panel':return S.panels(g,*p) or []
 if mode=='block':
  h,w=p
  if g.h%h or g.w%w:return []
  return [g.x[i:i+h,j:j+w] for i in range(0,g.h,h) for j in range(0,g.w,w)]
 p,style=p;out=[]
 for m in g.objects(p):
  b=B.bbox(m);a=g.x[b]
  if style=='full':out.append(a)
  elif style=='isolated':out.append(np.where(m[b],a,g.bg))
  elif min(a.shape)>2:out.append(a[1:-1,1:-1])
 return out
def region_specs(g,y):
 for ax in (0,1):
  for mode,k in [('equal',n) for n in range(2,11)]+[('separator',n) for n in range(2,11)]+[('solid',c) for c in S.colors(g.x)]:
   yield ('panel',ax,mode,k)
 for h,w in set((y.shape,y.shape[::-1])):
  if not g.h%h and not g.w%w and g.x.size>h*w:yield ('block',h,w)
 for p,sty in product(PARTS,('full','isolated','interior')):yield ('object',p,sty)
def choose(ps,bg,k,sel):
 if not ps:return None
 sig=[signature(a,bg,k) for a in ps];cnt=Counter(sig)
 scores={'minfreq':[cnt[s] for s in sig],'maxfreq':[-cnt[s] for s in sig],'minarea':[np.count_nonzero(a!=bg) for a in ps],'maxarea':[-np.count_nonzero(a!=bg) for a in ps],'maxcolors':[-len(np.unique(a)) for a in ps],'mincolors':[len(np.unique(a)) for a in ps]}[sel]
 return ps[int(np.argmin(scores))]
def tensor(g,scale,mode):
 a,b=scale;x=g.x;h,w=x.shape
 if min(a,b)<1 or max(h*a,w*b)>30:return None
 R=np.repeat(np.repeat(x,a,0),b,1);T=np.tile(x,(a,b))
 if mode=='gate_tile':return np.where(R!=g.bg,T,g.bg)
 if mode=='gate_repeat':return np.where(T!=g.bg,R,g.bg)
 if mode=='xor':return np.where((T!=g.bg)^(R!=g.bg),np.where(R!=g.bg,R,T),g.bg)
 if mode=='equal':return np.where(R==T,R,g.bg)
 if mode=='sub':return np.where(T==g.bg,R,g.bg)
 return R

def mask_atoms(g):
 for r in ('fg','rare','common')+tuple(S.colors(g.x)):
  yield ('seed',r),lambda t,r=r:t.seed(r),1.
  for dy,dx in product(range(-3,4),repeat=2):
   if not dy and not dx:continue
   yield ('shift',r,dy,dx),lambda t,r=r,dy=dy,dx=dx:A.shift(t.seed(r),dy,dx),2.+.1*(abs(dy)+abs(dx))
  for dy,dx in A.DIR:
   yield ('ray',r,dy,dx),lambda t,r=r,dy=dy,dx=dx:np.logical_or.reduce([A.shift(t.seed(r),i*dy,i*dx) for i in range(1,max(t.h,t.w)+1)]),3.
 for p in PARTS:
  if not 1<=len(g.objects(p))<=25:continue
  for sel in [('all','all')]+[(f,d) for f,d in product(('area','width','height','density','holes','shape_freq'),('min','max'))]:
   for k,params in [('relative',A.DIR),('reflect',A.DIR),('project',list(product((0,1),repeat=2))),('outline',list(product((1,2),('taxicab','chessboard')))),('corner',list(product((0,1),repeat=2)))]:
    for param in params:yield (p,sel,k,param),lambda t,p=p,sel=sel,k=k,param=param:object_mask(t,p,sel,k,param),3.2+.5*(sel[0]!='all')
def object_mask(g,p,sel,k,param):
 z=np.zeros_like(g.x,bool);obs=g.objects(p)
 for i in g.select(p,sel):
  m=obs[i];b=B.bbox(m);a,b,c,d=b[0].start,b[0].stop,b[1].start,b[1].stop;h,w=b-a,d-c
  if k=='relative':dy,dx=param;z|=A.shift(m,dy*h,dx*w)
  elif k=='reflect':
   dy,dx=param;yy,xx=np.where(m);yy=2*a-1-yy if dy==-1 else 2*b-1-yy if dy==1 else yy;xx=2*c-1-xx if dx==-1 else 2*d-1-xx if dx==1 else xx;ok=(yy>=0)&(yy<g.h)&(xx>=0)&(xx<g.w);z[yy[ok],xx[ok]]=1
  elif k=='project':
   ax,which=param;yy,xx=np.where(m)
   if ax==0:z[0 if which==0 else g.h-1,xx]=1
   else:z[yy,0 if which==0 else g.w-1]=1
  elif k=='outline':dist,metric=param;z|=nd.distance_transform_cdt(~m,metric=metric)==dist
  elif k=='corner':yy,xx=param;z[a if yy==0 else b-1,c if xx==0 else d-1]=1
 return z

def solve(support,queries,oldrows,stage='all'):
 gs=[A.Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];qs=[A.Scene(q) for q in queries];g=gs[0];y=ys[0];out={S.key([S.arr(a) for a in r['pred']]):{k:v for k,v in r.items() if k!='correct'} for r in oldrows};stats=Counter();adds=Counter()
 def add(kind,name,ps,cost):
  if not all(A.valid(a) for a in ps):return
  key=S.key(ps)
  if key in out:return
  adds[kind]+=1;out[key]=dict(pred=[S.arr(a).tolist() for a in ps],name=str(name),cost=cost,votes=1,feat=dict(kind=kind,cost=cost,supports=len(gs)))
 def check(kind,name,fn,cost,palette=False):
  stats[kind]+=1;a=fn(g)
  if not A.valid(a) or a.shape!=y.shape:return
  if not palette:
   if B.eq(a,y) and all(B.eq(fn(t),v) for t,v in zip(gs[1:],ys[1:])):add(kind,name,[fn(t) for t in qs],cost)
  else:
   if A.fit_palette([a],[y]) is None:return
   lut=A.fit_palette([a]+[fn(t) for t in gs[1:]],ys)
   if lut is not None:
    ps=[fn(t) for t in qs]
    if all(A.valid(a) for a in ps):add(kind,(name,lut.tolist()),[lut[a] for a in ps],cost+.2*np.count_nonzero(lut!=np.arange(10)))
 if stage in ('all','quotient'):
  for spec in region_specs(g,y):
   ps=regions(g,spec)
   if len(ps)<2 or not any(a.shape in (y.shape,y.shape[::-1]) for a in ps):continue
   for k,sel in product(('exact','mask','palette','orbit','hist'),('minfreq','maxfreq','minarea','maxarea','maxcolors','mincolors')):
    a=choose(ps,g.bg,k,sel)
    for d in range(8):
     if B.basic(a,d).shape!=y.shape:continue
     def fn(t):
      a=choose(regions(t,spec),t.bg,k,sel);return None if a is None else B.basic(a,d)
     check('region_quotient',(spec,k,sel,d),fn,6.4+.2*(d!=0),True)
  scales=[]
  if all(v.shape[0]%t.h==v.shape[1]%t.w==0 for t,v in zip(gs,ys)):
   ratios={(v.shape[0]//t.h,v.shape[1]//t.w) for t,v in zip(gs,ys)}
   if len(ratios)==1:
    ratio=next(iter(ratios));scales.append(('constant',lambda t:ratio))
  def quantity(t,f):
   cs=np.bincount(t.x[t.x!=t.bg],minlength=10);cs=cs[cs>0];return {'palette':len(np.unique(t.x)),'fg_palette':len(cs),'nonzero':int((t.x!=t.bg).sum()),'max_count':max(cs,default=1),'min_count':min(cs,default=1)}[f]
  for f in ('palette','fg_palette','nonzero','max_count','min_count'):
   scales.append((f,lambda t,f=f:(quantity(t,f),)*2))
  for f,scale in scales:
   if any((t.h*scale(t)[0],t.w*scale(t)[1])!=v.shape for t,v in zip(gs,ys)):continue
   for mode in ('repeat','gate_tile','gate_repeat','xor','equal','sub'):
    check('tensor_morphism',(f,mode),lambda t:tensor(t,scale(t),mode),6.5,True)
 if stage in ('all','cover') and all(t.x.shape==v.shape for t,v in zip(gs,ys)):
  cs=sorted(set(int(c) for t,v in zip(gs,ys) for c in np.unique(v[t.x!=v])))
  if not 1<=len(cs)<=5:return list(out.values()),dict(stats),dict(adds)
  positives={c:[(t.x!=c)&(v==c) for t,v in zip(gs,ys)] for c in cs};neg={c:[v!=c for v in ys] for c in cs};bank={c:{} for c in cs}
  for name,fn,cost in mask_atoms(g):
   a=fn(g);stats['mask_atoms']+=1
   for c in cs:
    if (a&neg[c][0]).any():continue
    ms=[a]+[fn(t) for t in gs[1:]]
    if any((m&n).any() for m,n in zip(ms,neg[c])):continue
    vec=np.concatenate([(m&p).ravel() for m,p in zip(ms,positives[c])]);key=np.packbits(vec).tobytes()
    if not vec.any():continue
    if key not in bank[c] or bank[c][key][0]>cost:bank[c][key]=(cost,name,fn,vec)
  solutions=[]
  for c in cs:
   target=np.concatenate([p.ravel() for p in positives[c]]);rest=target.copy();atoms=list(bank[c].values());chosen=[]
   while rest.any() and len(chosen)<6 and atoms:
    atom=max(atoms,key=lambda a:np.count_nonzero(a[3]&rest)/a[0]);gain=atom[3]&rest
    if not gain.any():break
    chosen.append(atom);rest&=~gain
   if rest.any():break
   solutions.append((c,chosen))
  if len(solutions)==len(cs):
   def render(t):
    z=t.x.copy()
    for c,atoms in solutions:
     for _,_,fn,_ in atoms:z[fn(t)]=c
    return z
   check('relational_cover',[(c,[a[1] for a in atoms]) for c,atoms in solutions],render,5.+sum(a[0] for c,atoms in solutions for a in atoms)*.6)
 return list(out.values()),dict(stats),dict(adds)
