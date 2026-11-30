"""Task-local relational transformations, tensor substitutions and sparse structural rules."""
import numpy as np
from scipy import ndimage as nd
from itertools import product
from collections import Counter
from sklearn.tree import DecisionTreeClassifier
import advanced as A,base as B,compose as C,structural as S,learned as L,rewrite as R

def bridge(g,role,axis,how,c):
 x=g.x;bg=g.bg;seed=g.seed(role);lab,n=nd.label(seed);z=x.copy()
 if n<2:return z
 axes=(0,1) if axis==2 else (axis,)
 for ax in axes:
  a=lab if ax==1 else lab.T;v=z if ax==1 else z.T;u=x if ax==1 else x.T
  for i,row in enumerate(a):
   ids=np.flatnonzero(row)
   for j,k in zip(ids[:-1],ids[1:]):
    if row[j]==row[k] or k-j<=1:continue
    if how=='same' and u[i,j]!=u[i,k]:continue
    if how=='empty' and np.any(u[i,j+1:k]!=bg):continue
    v[i,j+1:k]=np.where(u[i,j+1:k]==bg,u[i,j] if c=='source' else c,v[i,j+1:k])
 return z

def object_features(g,p,mode):
 x=g.x;h,w=x.shape;fs=[x.astype(float)];obs=g.objects(p);pr=g.properties(p)
 def put(a):fs.append(np.broadcast_to(a,x.shape).astype(float))
 fg=x!=g.bg;put(fg)
 if not obs:return None
 vals={f:np.zeros_like(x,float) for f in ('local_y','local_x','end_y','end_x','frac_y','frac_x','center_y','center_x','inside','outside','dist','deg4','deg8','h_degree','v_degree','d_degree','a_degree','endpoint','border','hole','hole_count','hole_dist','shape_rank','size_rank','bbox_density','same_color_neighbors','norm_area','eccentricity')}
 for i,m in enumerate(obs):
  b=B.bbox(m);a=m[b];H,W=a.shape;rr,cc=np.indices(a.shape);hole=nd.binary_fill_holes(a)&~a;pts=np.argwhere(a);cov=(pts-pts.mean(0)).T@(pts-pts.mean(0));eig=np.linalg.eigvalsh(cov);k4=nd.convolve(a.astype(int),np.array([[0,1,0],[1,0,1],[0,1,0]]),mode='constant');k8=nd.convolve(a.astype(int),np.ones((3,3),int),mode='constant')-a;d=[A.shift(a,*v) for v in A.DIR];dist=nd.distance_transform_edt(np.pad(a,1))[1:-1,1:-1];mask=np.ones(a.shape,bool) if mode=='box' else a
  vv=dict(local_y=rr,local_x=cc,end_y=H-1-rr,end_x=W-1-cc,frac_y=rr/max(1,H-1),frac_x=cc/max(1,W-1),center_y=abs(rr-(H-1)/2),center_x=abs(cc-(W-1)/2),inside=a,outside=~a,dist=dist,deg4=k4,deg8=k8,h_degree=d[0].astype(int)+d[1],v_degree=d[2].astype(int)+d[3],d_degree=d[4].astype(int)+d[5],a_degree=d[6].astype(int)+d[7],endpoint=k4==1,border=a&~nd.binary_erosion(a),hole=hole,hole_count=nd.label(hole)[1],hole_dist=nd.distance_transform_edt(~hole) if hole.any() else np.full(a.shape,100),shape_rank=pr['shape_freq'][i],size_rank=np.mean(pr['area']<=pr['area'][i]),bbox_density=a.mean(),same_color_neighbors=k8,norm_area=m.sum()/x.size,eccentricity=1-eig[0]/max(eig[1],1e-9))
  for f,v in vv.items():vals[f][b][mask]=np.broadcast_to(v,a.shape)[mask]
 for a in vals.values():put(a)
 for f in ('area','height','width','density','holes','perimeter','sym_h','sym_v','shape_freq','color_freq','degree','row_degree','col_degree'):
  a=np.zeros_like(x,float)
  for i,m in enumerate(obs):a[m]=pr[f][i]
  put(a)
 for r in ('fg','bg','rare','common'):
  for f in ('interior_depth','row_gap','col_gap','ray_count','opposite_ray','local_surprise','voronoi_margin','harmonic'):
   put(g.advanced(r,f,1))
 return np.stack(fs,axis=-1).reshape(x.size,-1)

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
 same=all(t.x.shape==v.shape for t,v in zip(gs,ys))
 if same:
  for r,ax,how,c in product(('fg','rare','common')+tuple(S.colors(g.x)),range(3),('same','empty','all'),('source',)+tuple(S.colors(y))):
   check('graph_bridge',(r,ax,how,c),lambda t:bridge(t,r,ax,how,c),5.4)
  if len(gs)>=2:
   # Fit depth-bounded trees on typed object-local coordinates and topology, and verify held-out demonstrations.
   for p,mode in product((('colors',1,0),('colors',2,0),('fg',1,0),('fg',2,0),('color_groups',1,0)),('mask','box')):
    xs=[object_features(t,p,mode) for t in gs]
    if any(a is None for a in xs):continue
    targets=[v.ravel() for v in ys]
    for depth in (2,3,4,5,6):
     stats['object_tree']+=1
     def fit(ix):return DecisionTreeClassifier(max_depth=depth,min_samples_leaf=2,random_state=0).fit(np.concatenate([xs[i] for i in ix]),np.concatenate([targets[i] for i in ix]))
     m=fit(range(len(gs)))
     if not all(np.array_equal(m.predict(a),b) for a,b in zip(xs,targets)):continue
     loo=sum(np.array_equal(fit([j for j in range(len(gs)) if j!=i]).predict(xs[i]),targets[i]) for i in range(len(gs)))
     if loo<max(1,len(gs)-1):continue
     ps=[]
     for t in qs:
      a=object_features(t,p,mode)
      if a is None:break
      ps.append(m.predict(a).reshape(t.x.shape))
     if len(ps)==len(qs):add('object_tree',(p,mode,depth,m.tree_.node_count,loo),ps,6+.12*m.tree_.node_count)
 # Tensor-valued morphisms: split each output into blocks per input cell, infer reusable block templates.
 ratios=[]
 for t,v in zip(gs,ys):
  h,w=t.x.shape;H,W=v.shape
  if H%h or W%w:break
  ratios.append((H//h,W//w))
 if len(ratios)==len(gs) and all(max(k)<=10 and min(k)>=1 for k in ratios) and max(ratios[0])>1:
  def role(t,c,mode):
   if mode=='color':return c
   if mode=='binary':return int(c!=t.bg)
   if mode=='rare':return 0 if c==t.bg else 1 if t.seed('rare')[t.x==c].all() else 2
   return 0 if c==t.bg else 1 if t.seed('common')[t.x==c].all() else 2
  # Same shape blocks across supports, learned exact per-role substitution.
  if len(set(ratios))==1:
   dy,dx=ratios[0]
   for mode in ('color','binary','rare','common'):
    stats['tensor_template']+=1;table={};ok=True
    for t,v in zip(gs,ys):
     for i,j in np.ndindex(t.x.shape):
      k=role(t,int(t.x[i,j]),mode);b=v[i*dy:(i+1)*dy,j*dx:(j+1)*dx]
      if k in table and not B.eq(table[k],b):ok=False;break
      table[k]=b.copy()
     if not ok:break
    if ok:
     def render(t):
      z=np.empty((t.h*dy,t.w*dx),np.int8)
      for i,j in np.ndindex(t.x.shape):
       k=role(t,int(t.x[i,j]),mode)
       if k not in table:return None
       z[i*dy:(i+1)*dy,j*dx:(j+1)*dx]=table[k]
      return z
     add('tensor_template',(mode,dy,dx,{k:b.tolist() for k,b in table.items()}),[render(t) for t in qs],6+.1*sum(b.size for b in table.values()))
  # Variable-scale conditional Kronecker transformations: same input pattern reused at different cells.
  for gate,source,d in product(('fg','rare','common'),('raw','fg','rare','common'),range(8)):
   for mode in ('source','cell','fixed'):
    for c in S.colors(y) if mode=='fixed' else [None]:
     def render(t):
      mask=t.seed(gate);a=B.basic(t.x,d);s=B.basic(t.seed(source),d) if source!='raw' else a!=t.bg
      H,W=a.shape
      if max(t.h*H,t.w*W)>30:return None
      z=np.full((t.h*H,t.w*W),t.bg,np.int8)
      for i,j in np.argwhere(mask):
       z[i*H:(i+1)*H,j*W:(j+1)*W]=np.where(s,a if mode=='source' else t.x[i,j] if mode=='cell' else c,t.bg)
      return z
     check('conditional_tensor',(gate,source,d,mode,c),render,6.)
 # Reconstruct tile patterns from arbitrary grids via structural equivalence and most-frequent/unique shapes.
 for ax in (0,1):
  for typ,k in [('equal',i) for i in range(2,9)]+[('separator',i) for i in range(2,9)]+[('solid',c) for c in S.colors(g.x)]:
   spec=(ax,typ,k);ps=S.panels(g,*spec)
   if ps is None or len({a.shape for a in ps})!=1 or ps[0].shape not in (y.shape,y.shape[::-1]):continue
   for equivalence,select,d in product(('mask','canonical','palette','raw'),('rare','common'),range(8)):
    def choose(t):
     pp=S.panels(t,*spec)
     if pp is None or len({a.shape for a in pp})!=1:return None
     def code(a):
      if equivalence=='raw':return a.tobytes()
      if equivalence=='mask':return (a!=S.dom(a)).tobytes()
      if equivalence=='canonical':return min((B.basic(a!=S.dom(a),j).tobytes() for j in range(8)))
      tab={};return bytes([tab.setdefault(int(c),len(tab)) for c in a.ravel()])
     keys=[code(a) for a in pp];counts=Counter(keys);i=(min if select=='rare' else max)(range(len(pp)),key=lambda i:counts[keys[i]])
     return B.basic(pp[i],d)
    stats['quotient_panel']+=1;xs=[choose(t) for t in gs];lut=A.fit_palette(xs,ys)
    if lut is not None:add('quotient_panel',(spec,equivalence,select,d,lut.tolist()),[None if (a:=choose(t)) is None else lut[a] for t in qs],5.8)
 return list(out.values()),dict(stats),dict(adds)
