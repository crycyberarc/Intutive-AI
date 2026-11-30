"""FAM 100K: continuous relational fields and exact support-constrained search."""
from itertools import product
from collections import Counter
import numpy as np
from scipy import ndimage as nd
from scipy.fft import dctn,idctn
import base as B, compose as C, structural as S, learned as L
NEW=('taxicab','chess','interior_depth','gaussian','contrast','opening','closing','hole_depth','component_rank','eccentricity','compactness','hole_ratio','isolation','harmonic','spectral','autocorr','row_gap','col_gap','ray_count','opposite_ray','local_agreement','local_surprise','voronoi_margin','convex_span')
FAMILIES=tuple(B.FIELDS)+NEW
SCALES=(1,2,3,4,5)
THRESHOLDS=tuple(i/18 for i in range(1,18))
CATALOG_SIZE=len(B.ROLES)*len(FAMILIES)*len(SCALES)*len(THRESHOLDS)*2
DIR=((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(1,-1),(-1,1))
def shift(a,dy,dx):
 z=np.zeros_like(a);h,w=a.shape
 if abs(dy)>=h or abs(dx)>=w:return z
 z[max(0,dy):min(h,h+dy),max(0,dx):min(w,w+dx)]=a[max(0,-dy):min(h,h-dy),max(0,-dx):min(w,w-dx)];return z
def norm(a):return a/max(1e-9,float(a.max()))
class Scene(C.Scene):
 def advanced(self,r,f,s):
  if f in B.FIELDS:return self.field(r,f,s).astype(float)
  k=('advanced',r,f,s)
  if k in self.cache:return self.cache[k]
  a=self.seed(r);u=a.astype(float);h,w=a.shape;zero=np.zeros_like(u)
  if not a.any():return zero
  if f in ('taxicab','chess'):v=np.exp(-nd.distance_transform_cdt(~a,metric='taxicab' if f=='taxicab' else 'chessboard')/s)
  elif f=='interior_depth':v=norm(nd.distance_transform_edt(np.pad(a,1))[1:-1,1:-1])**(1/s)
  elif f=='gaussian':v=nd.gaussian_filter(u,s/2,mode='constant')
  elif f=='contrast':v=np.abs(u-nd.uniform_filter(u,2*s+1))
  elif f in ('opening','closing'):v=(nd.binary_opening if f=='opening' else nd.binary_closing)(a,iterations=s)
  elif f=='hole_depth':v=norm(nd.distance_transform_edt(nd.binary_fill_holes(a)&~a))**(1/s)
  elif f in ('component_rank','eccentricity','compactness','hole_ratio','isolation'):
   lab,n=nd.label(a,nd.generate_binary_structure(2,1 if s%2 else 2));v=zero.copy();sizes=np.bincount(lab.ravel())[1:];pts=[np.argwhere(lab==i) for i in range(1,n+1)];centers=np.array([p.mean(0) for p in pts]);dist=np.linalg.norm(centers[:,None]-centers[None,:],axis=-1);np.fill_diagonal(dist,np.inf)
   for i,p in enumerate(pts):
    m=lab==i+1;area=len(p)
    if f=='component_rank':q=np.mean(sizes<=area)
    elif f=='eccentricity':
     e=np.linalg.eigvalsh((p-p.mean(0)).T@(p-p.mean(0)));q=1-e[0]/max(e[1],1e-9)
    elif f=='compactness':q=min(1,4*np.pi*area/max(1,np.count_nonzero(m&~nd.binary_erosion(m)))**2)
    elif f=='hole_ratio':q=(nd.binary_fill_holes(m)&~m).sum()/max(1,nd.binary_fill_holes(m).sum())
    else:q=1 if n==1 else min(1,dist[i].min()/max(h,w))
    v[m]=q
  elif f=='harmonic':
   v=u.copy()
   for _ in range(2*s):v=np.maximum(u,nd.convolve(v,np.array([[0,.25,0],[.25,0,.25],[0,.25,0]]),mode='constant'))
  elif f=='spectral':
   c=dctn(u,norm='ortho');c[min(h,s+1):,:]=0;c[:,min(w,s+1):]=0;v=np.clip(idctn(c,norm='ortho'),0,1)
  elif f=='autocorr':v=sum(shift(u,dy*s,dx*s) for dy,dx in DIR)/8
  elif f in ('row_gap','col_gap'):
   b=a if f=='row_gap' else a.T;v=(np.maximum.accumulate(b,1)&np.maximum.accumulate(b[:,::-1],1)[:,::-1])&~b;v=v if f=='row_gap' else v.T
  elif f in ('ray_count','opposite_ray','convex_span'):
   rays=[np.logical_or.reduce([shift(a,dy*i,dx*i) for i in range(1,min(max(h,w),s*6)+1)]) for dy,dx in DIR]
   v=np.mean(rays,axis=0) if f=='ray_count' else np.mean([rays[i]&rays[i+1] for i in range(0,8,2)],axis=0) if f=='opposite_ray' else np.logical_or.reduce([rays[i]&rays[i+1] for i in range(0,8,2)])
  elif f=='local_agreement':v=sum((self.x==shift(self.x,dy*s,dx*s)).astype(float) for dy,dx in DIR)/8*u
  elif f=='local_surprise':v=(1-nd.uniform_filter(u,2*s+1,mode='constant'))*u
  elif f=='voronoi_margin':
   b=(self.x!=self.bg)&~a;da=nd.distance_transform_edt(~a);db=nd.distance_transform_edt(~b) if b.any() else np.full_like(da,max(h,w));v=1/(1+np.exp(np.clip((da-db)/s,-60,60)))
  else:raise ValueError(f)
  self.cache[k]=np.asarray(v,float);return self.cache[k]
def valid(a):return a is not None and a.ndim==2 and a.size and max(a.shape)<=30 and np.all((a>=0)&(a<=9))
def fit_palette(xs,ys):
 lut=np.arange(10,dtype=np.int8);seen={}
 for a,y in zip(xs,ys):
  if a is None or a.shape!=y.shape:return None
  for c in np.unique(a):
   u=np.unique(y[a==c]);c=int(c)
   if len(u)!=1 or (c in seen and seen[c]!=u[0]):return None
   seen[c]=int(u[0]);lut[c]=u[0]
 return lut
def grid_ops(g):
 for d in range(1,8):yield ('d4',d)
 for m in ('compress','remove_blank','crop_bg','mirror4'):yield ('expand',m,0)
 for a,b in product(range(1,5),repeat=2):
  if (a,b)!=(1,1):
   for m in ('tile','repeat','downsample'):yield ('expand',m,(a,b))
 for r in ('fg','rare','common')+tuple(S.colors(g.x)):yield ('crop',r)
 for ax in (0,1):
  for m,k in [('equal',2),('equal',3),('equal',4),('separator',2),('separator',3),('separator',4)]+[('solid',c) for c in S.colors(g.x)]:
   ps=S.panels(g,ax,m,k)
   if ps is not None:
    for i in range(min(len(ps),5)):yield ('panel',ax,m,k,i)
 for p in [('colors',1,0),('fg',1,0),('fg',2,0),('color_groups',1,0)]:
  if len(g.objects(p))<2:continue
  for f in ('area','width','height','density','holes','shape_freq','color_freq','center','top','left'):
   for d in ('min','max'):yield ('object',p,(f,d))
 for a,m in product((0,1),('fill','span','first','last','gravity','gravity_reverse','between')):yield ('stripe',a,m)
 for r,axis,mode in product(('fg','rare','common'),(0,1),('counts','sorted_counts','binary_counts','packed')):yield ('hist',r,axis,mode)
 for p in (('colors',1,0),('fg',1,0),('color_groups',1,0)):
  for order,axis,mode in product(('top','left','area','color'),(0,1),('colors','sizes','pack')):yield ('aggregate',p,order,axis,mode)
def apply(g,op):
 typ,*a=op;x=g.x;bg=g.bg
 if typ=='d4':return B.basic(x,a[0])
 if typ=='expand':
  m,k=a
  if m in ('repeat','tile') and max(x.shape[0]*k[0],x.shape[1]*k[1])>30:return None
  return S.expansion(g,m,k)
 if typ=='crop':
  b=B.bbox(g.seed(a[0]));return x[b] if b else None
 if typ=='panel':
  ps=S.panels(g,*a[:3]);return ps[a[3]] if ps is not None and len(ps)>a[3] else None
 if typ=='object':return L.choose_object(g,a[0],a[1],1)
 if typ=='stripe':return S.stripes(g,*a)
 if typ=='hist':
  r,axis,mode=a;m=g.seed(r);n=m.sum(axis);c=S.dom(x[m]) if m.any() else bg
  if mode=='sorted_counts':n=np.sort(n)[::-1]
  if mode in ('counts','sorted_counts'):return n[None,:].astype(np.int8) if n.max()<=9 else None
  if mode=='binary_counts':return np.where(np.arange(max(1,n.max()))[:,None]<n[None,:],c,bg).astype(np.int8)
  return (x[m] if axis==0 else x.T[m.T])[None,:] if m.sum()<=30 else None
 if typ=='aggregate':
  p,order,axis,mode=a;obs=g.objects(p)
  if not obs or len(obs)>30:return None
  cs=[S.dom(x[m]) for m in obs];v=cs if order=='color' else g.properties(p)[order];idx=np.argsort(v,kind='stable')
  if mode=='colors':z=np.array([cs[i] for i in idx],np.int8)[None,:]
  elif mode=='sizes':
   sz=[obs[i].sum() for i in idx]
   if max(sz)>9:return None
   z=np.array(sz,np.int8)[None,:]
  else:
   ps=[np.where(obs[i],x,bg)[B.bbox(obs[i])] for i in idx];h=max(t.shape[0] for t in ps);w=sum(t.shape[1] for t in ps)
   if max(h,w)>30:return None
   z=np.full((h,w),bg,np.int8);j=0
   for t in ps:z[:t.shape[0],j:j+t.shape[1]]=t;j+=t.shape[1]
  return z if axis==1 else z.T
 raise ValueError(op)
def solve(support,queries,oldrows,stage='both'):
 gs=[Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];qs=[Scene(q) for q in queries];g=gs[0];y=ys[0];out={S.key([S.arr(a) for a in r['pred']]):{k:v for k,v in r.items() if k!='correct'} for r in oldrows};stats=Counter();added=Counter()
 def add(kind,name,ps,cost):
  if not all(valid(a) for a in ps):return
  key=S.key(ps)
  if key in out:return
  added[kind]+=1;out[key]=dict(pred=[S.arr(a).tolist() for a in ps],name=str(name),cost=cost,votes=1,feat=dict(kind=kind,cost=cost,supports=len(gs)))
 if stage in ('fields','both') and all(t.x.shape==v.shape for t,v in zip(gs,ys)):
  actions=[]
  for c in S.colors(y):
   if all(np.all((t.x==v)|(v==c)) for t,v in zip(gs,ys)):actions.append(('paint',c))
   if all(np.all((v==t.bg)|(v==c)) for t,v in zip(gs,ys)):actions.append(('binary',c))
  if all(np.all((v==t.x)|(v==t.bg)) for t,v in zip(gs,ys)):actions.append(('keep',None))
  def constraints(t,v,act,c):
   if act=='paint':return t.x!=v,v!=c
   if act=='binary':return v!=t.bg,v==t.bg
   return (v==t.x)&(t.x!=t.bg),(v!=t.x)&(t.x!=t.bg)
  def render(t,r,f,s,th,pol,act,c):
   m=t.advanced(r,f,s)>=th
   if pol:m=~m
   return np.where(m,c,t.x) if act=='paint' else np.where(m,c if act=='binary' else t.x,t.bg)
  if actions:
   roles=('fg','bg','rare','common')+tuple(S.colors(g.x))
   for r,f,s in product(roles,FAMILIES,SCALES):
    a=g.advanced(r,f,s);stats['field_evaluations']+=1
    for act,c in actions:
     pos,neg=constraints(g,y,act,c)
     for pol in (0,1):
      p,n=(neg,pos) if pol else (pos,neg)
      lo=float(a[n].max()) if n.any() else -1.;hi=float(a[p].min()) if p.any() else 2.
      stats['threshold_interval_checks']+=1
      if not lo<hi:continue
      for t,v in zip(gs[1:],ys[1:]):
       b=t.advanced(r,f,s);p,n=constraints(t,v,act,c);p,n=(n,p) if pol else (p,n)
       lo=max(lo,float(b[n].max())) if n.any() else lo;hi=min(hi,float(b[p].min())) if p.any() else hi
       if not lo<hi:break
      if not lo<hi:continue
      ts=[th for th in THRESHOLDS if lo<th<=hi];ts=sorted(ts,key=lambda th:abs(th-.5))[:2]
      if not ts and 0<=hi<=1:ts=[(max(0,lo)+hi)/2] if hi>max(0,lo) else []
      for th in ts:
       stats['field_verified']+=1
       if all(B.eq(render(t,r,f,s,th,pol,act,c),v) for t,v in zip(gs,ys)):add('advanced_field',(r,f,s,th,pol,act,c),[render(t,r,f,s,th,pol,act,c) for t in qs],5.6+.15*s+.2*pol)
 if stage in ('grid','both'):
  bank=[];seen=set();initial=S.key([t.x for t in gs])
  def run(ops,xs,cost):
   stats['grid_programs']+=1
   if not all(valid(a) for a in xs):return
   lut=fit_palette(xs,ys)
   if lut is None:return
   ps=[]
   for q in qs:
    z=q.x
    for op in ops:
     z=apply(Scene(z),op)
     if not valid(z):break
    if not valid(z):return
    ps.append(lut[z])
   add('typed_grid',(ops,lut.tolist()),ps,cost+.2*np.count_nonzero(lut!=np.arange(10)))
  for op in grid_ops(g):
   a=apply(g,op)
   if not valid(a):continue
   xs=[a]+[apply(t,op) for t in gs[1:]]
   if not all(valid(z) for z in xs):continue
   run((op,),xs,5.)
   k=S.key(xs)
   if k in seen or k==initial:continue
   seen.add(k);h,w=a.shape;H,W=y.shape
   score=min(abs(h-H)+abs(w-W),abs(w-H)+abs(h-W))+.1*abs(np.log(a.size/y.size))
   bank.append((score,op,xs))
  for _,op,xs in sorted(bank,key=lambda t:t[0])[:10]:
   ms=[Scene(a) for a in xs];m=ms[0]
   for op2 in grid_ops(m):
    a=apply(m,op2)
    if not valid(a) or a.shape!=y.shape:continue
    run((op,op2),[a]+[apply(t,op2) for t in ms[1:]],7.)
 return list(out.values()),dict(stats),dict(added)
