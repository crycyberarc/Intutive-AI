"""Typed equivalence relations and graph reconstruction on spatial lattices."""
from collections import Counter
from itertools import product
import numpy as np
from scipy import ndimage as nd
import base as B, structural as S, advanced as A

def graph_labels(g,kind,r,k):
 x=g.x;h,w=x.shape;i,j=np.indices(x.shape);a=g.seed(r)
 if kind=='component':return nd.label(a,nd.generate_binary_structure(2,k))[0]
 if kind=='complement':return nd.label(~a,nd.generate_binary_structure(2,k))[0]
 if kind=='axis_segments':
  v=a if k==0 else a.T;z=np.zeros_like(v,int);q=0
  for n,row in enumerate(v):
   lab,N=nd.label(row);z[n]=np.where(lab>0,lab+q,0);q+=N
  return z if k==0 else z.T
 if kind=='stripes':
  # Boundaries between parallel stripes defined by changes in the row/column mode.
  v=x if k==0 else x.T;cs=np.array([S.dom(row) for row in v]);lab=np.cumsum(np.r_[True,cs[1:]!=cs[:-1]]);z=np.broadcast_to(lab[:,None],v.shape)
  return z if k==0 else z.T
 if kind=='projection':
  # Equivalence class induced by closest seed row/column.
  p=np.flatnonzero(a.any(1 if k==0 else 0));coord=i if k==0 else j
  if not len(p):return np.zeros_like(x,int)
  return np.argmin(abs(coord[:,:,None]-p),axis=2)+1
 return None

def graph_render(g,kind,r,k,seed,mode,axis):
 lab=graph_labels(g,kind,r,k);x=g.x;z=x.copy();m=g.seed(seed)
 if lab is None:return None
 for q in np.unique(lab):
  if q==0:continue
  reg=lab==q;src=m&reg
  if not src.any():continue
  if mode=='whole':sel=reg
  elif mode=='project':
   s=np.any(src,axis=axis,keepdims=True);sel=reg&np.broadcast_to(s,x.shape)
  elif mode=='span':
   yy,xx=np.where(src);b=np.zeros_like(reg);b[yy.min():yy.max()+1,xx.min():xx.max()+1]=True;sel=reg&b
  elif mode=='boundary':sel=reg&~nd.binary_erosion(reg)
  elif mode=='holes':sel=nd.binary_fill_holes(reg)&~reg
  elif mode=='outside':sel=reg&~m
  else:raise ValueError(mode)
  z[sel]=S.dom(x[src])
 return z

def reflect_about(g,r,axis,position,side,mode):
 a=g.seed(r)
 if not a.any():return None
 yy,xx=np.where(a);v=yy if axis==0 else xx;center={'min':2*int(v.min()),'max':2*int(v.max()),'mid':int(v.min()+v.max())}[position]
 x=g.x;h,w=x.shape;i,j=np.indices(x.shape);u=i if axis==0 else j;v=center-u;ok=(v>=0)&(v<(h if axis==0 else w));v=v.clip(0,(h if axis==0 else w)-1);b=x[v,j] if axis==0 else x[i,v];take=ok&(b!=g.bg)
 if side=='positive':take&=u*2>center
 if side=='negative':take&=u*2<center
 if mode=='fill':take&=x==g.bg
 return np.where(take,b,x)

def lattice(g,missing,kind,axis,choice,minimum):
 # Learn an equivalence relation of repeated spatial coordinates from visible entries.
 x=g.x;h,w=x.shape;mask=g.seed(missing);i,j=np.indices(x.shape);best=None
 if not mask.any() or mask.all():return None
 if kind=='axis':periods=[(p,w) for p in range(minimum,h)] if axis==0 else [(h,p) for p in range(minimum,w)]
 else:periods=[(a,b) for a in range(minimum,h+1) for b in range(minimum,w+1) if a<h or b<w]
 periods.sort(key=lambda p:(p[0]*p[1],p))
 for a,b in periods:
  labels=(i%a)*b+j%b;ids=labels[~mask];v=x[~mask];table=np.full(a*b,-1,int);np.maximum.at(table,ids,v)
  if np.any(table[ids]!=v):continue
  if np.any(table[labels]<0):continue
  z=table[labels].astype(np.int8);best=z if choice=='fill' else z[:a,:b];break
 return best

def coord_bank(h,w):
 i,j=np.indices((h,w));a=h-1-i;b=w-1-j
 yield ('r',),i;yield ('c',),j;yield ('r_rev',),a;yield ('c_rev',),b
 for name,x in [('sum',i+j),('diff',i-j),('dist_edge',np.minimum(np.minimum(i,a),np.minimum(j,b))),('dist_corner',np.minimum(i,a)+np.minimum(j,b)),('diagonal',abs(i-j)),('antidiagonal',abs(i+j-w+1)),('cheb_corner',np.maximum(np.minimum(i,a),np.minimum(j,b))),('max',np.maximum(i,j)),('min',np.minimum(i,j)),('rowsym',np.minimum(i,a)),('colsym',np.minimum(j,b)),('r',i),('c',j),('rrev',a),('crev',b)]:
  if name not in ('r','c','rrev','crev'):yield (name,),x
  for p in range(2,7):yield (name,'mod',p),x%p
 for name,x in [('main_diag',i==j),('anti_diag',i+j==w-1),('boundary',(i==0)|(j==0)|(i==h-1)|(j==w-1)),('triangle',i<=j),('anti_triangle',i+j<=w-1)]:yield (name,),x.astype(int)

def dimension(g,k):
 name,val=k
 if name=='const':return val
 if name=='h':return g.h+val
 if name=='w':return g.w+val
 if name=='nfg':return int(g.seed('fg').sum())+val
 if name=='colors':return len(S.colors(g.x))+val
 if name=='comp':return nd.label(g.seed('fg'))[1]+val

def dims(gs,ys,ax):
 v=ys[0].shape[ax];ks=[('h',0),('w',0)]+[(k,d) for k in ('h','w','nfg','colors','comp') for d in (-2,-1,0,1,2)]+[('const',v)]
 return [k for k in dict.fromkeys(ks) if all(dimension(t,k)==y.shape[ax] for t,y in zip(gs,ys))][:4]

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
 same=all(t.x.shape==v.shape for t,v in zip(gs,ys));roles=('fg','bg','rare','common')+tuple(S.colors(g.x))
 if same:
  # A graph relation defines which pixels communicate, independent of absolute position.
  for kind in ('component','complement','stripes','projection','axis_segments'):
   for r,seed,mode,axis in product(roles,roles,('whole','project','span','boundary','holes'),(0,1)):
    k=axis+1 if kind in ('component','complement') else axis
    check('graph_class_propagation',(kind,r,k,seed,mode,axis),lambda t:graph_render(t,kind,r,k,seed,mode,axis),6.8)
  for r,ax,position,side,mode in product(roles,(0,1),('min','max','mid'),('both','positive','negative'),('fill','overwrite')):
   check('relative_symmetry',(r,ax,position,side,mode),lambda t:reflect_about(t,r,ax,position,side,mode),6.6)
 for r,kind,ax,mode,p in product(roles,('axis','2d'),(0,1),('fill','crop'),(1,2)):
  if kind=='2d' and ax:continue
  if mode=='fill' and not same:continue
  check('lattice_reconstruction',(r,kind,ax,mode,p),lambda t:lattice(t,r,kind,ax,mode,p),6.8+.3*(kind=='2d'))
 # Learn a small discrete algebra on output-coordinate equivalence classes. Shape determined from support only.
 if len(set(y.ravel()))<=6:
  for a,b in product(dims(gs,ys,0),dims(gs,ys,1)):
   banks=[dict(coord_bank(*v.shape)) for v in ys]
   for name in banks[0]:
    stats['coordinate_algebra']+=1;table={};ok=True
    for bank,v in zip(banks,ys):
     z=bank[name]
     for c in np.unique(z):
      u=np.unique(v[z==c]);key=int(c)
      if len(u)!=1 or (key in table and table[key]!=u[0]):ok=False;break
      table[key]=int(u[0])
     if not ok:break
    if not ok or len(table)>8:continue
    # Every support-derived coordinate class must occur in at least two demonstrations.
    if len(gs)>1 and any(sum(k in bank[name] for bank in banks)<2 for k in table):continue
    def fn(t):
     h,w=dimension(t,a),dimension(t,b)
     if not 1<=h<=30 or not 1<=w<=30:return None
     z=dict(coord_bank(h,w))[name];r=np.full(z.shape,-1,np.int8)
     for k,c in table.items():r[z==k]=c
     return r
    add('coordinate_algebra',(a,b,name,table),[fn(t) for t in qs],7.+.2*len(table)+.2*(a[0]=='const')+.2*(b[0]=='const'))
 return list(out.values()),dict(stats),dict(adds)
