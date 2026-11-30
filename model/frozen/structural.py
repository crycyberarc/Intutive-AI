"""FAM v0.3: grid-valued structural operators; frozen v0.2 candidate merger."""
import os,sys,json,time,zipfile,math
from collections import Counter
from itertools import product,combinations
import numpy as np
from scipy import ndimage as nd
import base as B
import compose as C

def arr(x):return np.asarray(x,dtype=np.int8)
def key(xs):return tuple((x.shape,arr(x).tobytes()) for x in xs)
def colors(x):return np.unique(x).tolist()
def dom(x):return int(np.bincount(x.ravel(),minlength=10).argmax())
def place(z,a,y,x,bg):
 h,w=a.shape;H,W=z.shape;Y=max(0,y);X=max(0,x);v=min(H,y+h);u=min(W,x+w)
 if Y>=v or X>=u:return
 a=a[Y-y:v-y,X-x:u-x];q=z[Y:v,X:u];q[:]=np.where(a!=bg,a,q)
def panels(g,axis,mode,k):
 x=g.x if axis==0 else g.x.T;H=x.shape[0]
 if mode=='equal':
  if H%k:return None
  ls=np.split(x,k,axis=0)
 elif mode=='separator':
  if (H-k+1)%k:return None
  h=(H-k+1)//k
  if h<1:return None
  ls=[x[i*(h+1):i*(h+1)+h] for i in range(k)]
 else:
  sep=np.all(x==x[:,:1],axis=1)&(x[:,0]==k);ix=np.flatnonzero(~sep)
  if not len(ix):return None
  ls=[x[a[0]:a[-1]+1] for a in np.split(ix,np.flatnonzero(np.diff(ix)>1)+1) if len(a)]
  if len(ls)<2:return None
 return ls if axis==0 else [a.T for a in ls]
def panelop(g,spec,op,bgm,col,flip):
 ps=panels(g,*spec)
 if ps is None or len(ps)>10:return None
 bg=g.bg if bgm==0 else 0 if bgm==1 else dom(ps[0])
 if op.startswith('pick'):
  n=[(a!=bg).sum() for a in ps];return ps[int(np.argmin(n) if op=='pick_min' else np.argmax(n))]
 if flip:ps=ps[:1]+[B.basic(a,flip) for a in ps[1:]]
 if len({a.shape for a in ps})!=1:return None
 a=np.stack(ps);m=a!=bg;n=m.sum(0)
 if op.startswith('overlay'):
  z=np.full_like(a[0],bg)
  for p in (a if op=='overlay' else a[::-1]):z=np.where(p!=bg,p,z)
  return z
 if op=='intersection_keep':return np.where(n==len(ps),a[0],bg)
 if op=='exclusive_keep':return np.where(n==1,np.max(np.where(m,a,-1),0),bg)
 v={'union':n>0,'intersection':n==len(ps),'xor':n%2==1,'none':n==0,'exact1':n==1,'notall':n<len(ps),'diff':m[0]&~m[1:].any(0),'equal':np.all(a==a[0],axis=0),'different':np.any(a!=a[0],axis=0)}[op]
 return np.where(v,col,bg)
def symfill(g,ks,missing):
 bg=g.bg if missing=='bg' else missing;z=g.x.copy()
 for k in ks:
  a=B.basic(z,k)
  if a.shape!=z.shape:return None
  z=np.where(z==bg,a,z)
 return z
def period(g,axis,missing,kind,pmin):
 bg=g.bg if missing=='bg' else missing;z=g.x if axis==1 else g.x.T;h,w=z.shape
 for p in range(pmin,w):
  a=np.full((h,p),bg,dtype=np.int8);ok=True
  for j in range(w):
   b=z[:,j];q=a[:,j%p];conf=(q!=bg)&(b!=bg)&(q!=b)
   if conf.any():ok=False;break
   a[:,j%p]=np.where(b!=bg,b,q)
  if ok and (a!=bg).any():
   v=np.tile(a,(1,math.ceil(w/p)))[:,:w] if kind=='fill' else a
   return v if axis==1 else v.T
 return None
def expansion(g,mode,k):
 x=g.x;bg=g.bg;h,w=x.shape
 if mode=='repeat':return np.repeat(np.repeat(x,k[0],0),k[1],1)
 if mode=='tile':return np.tile(x,k)
 if mode=='mirror_h':return np.concatenate((x,x[:,::-1]),1) if k==0 else np.concatenate((x[:,::-1],x),1)
 if mode=='mirror_v':return np.concatenate((x,x[::-1,:]),0) if k==0 else np.concatenate((x[::-1,:],x),0)
 if mode=='mirror4':
  a=np.concatenate((x,x[:,::-1]),1);return np.concatenate((a,a[::-1,:]),0)
 if mode=='kron':
  if max(h*h,w*w)>30:return None
  a=np.tile(x,(h,w));m=np.repeat(np.repeat(x!=bg,h,0),w,1);return np.where(m,a,bg)
 if mode=='kron_color':
  if max(h*h,w*w)>30:return None
  return np.where(np.tile(x!=bg,(h,w)),np.repeat(np.repeat(x,h,0),w,1),bg)
 if mode=='compress':
  a=x[np.r_[True,np.any(x[1:]!=x[:-1],axis=1)]];return a[:,np.r_[True,np.any(a[:,1:]!=a[:,:-1],axis=0)]]
 if mode=='remove_blank':return x[np.ix_(np.any(x!=bg,1),np.any(x!=bg,0))]
 if mode=='crop_bg':
  b=B.bbox(x!=bg);return x[b] if b else None
 if mode=='downsample':
  dy,dx=k
  if h%dy or w%dx:return None
  return x[::dy,::dx]
def obj(g,p,sel,mode,k):
 obs=g.objects(p);idx=g.select(p,sel);bg=g.bg;x=g.x
 if not idx or len(obs)>60:return None
 z=x.copy() if mode in ('stamp','move','gravity','recolor','complete','ray') else np.full_like(x,bg)
 if mode=='gravity':
  dy,dx=k;d=np.array(k);chosen=[obs[i] for i in idx];chosen.sort(key=lambda m:-np.max(np.argwhere(m)@d))
  for m in chosen:
   pts=np.argwhere(m);v=x[m];z[m]=bg
   while True:
    q=pts+d
    if not np.all((q>=0)&(q<np.array(z.shape))) or np.any(z[q[:,0],q[:,1]]!=bg):break
    pts=q
   z[pts[:,0],pts[:,1]]=v
  return z
 if mode=='complete':
  for i in idx:
   m=obs[i];b=B.bbox(m);a=np.where(m,x,bg)[b];best=None
   for j in range(len(obs)):
    if i==j:continue
    n=obs[j];q=np.where(n,x,bg)[B.bbox(n)]
    for d in ([0] if k==0 else range(8)):
     t=B.basic(q,d)
     if t.shape!=a.shape:continue
     mm=a!=bg;tt=t!=bg
     if np.any(mm&~tt) or tt.sum()<=mm.sum():continue
     if best is None or tt.sum()>np.count_nonzero(best!=bg):best=t
   if best is not None:z[b]=np.where((a==bg)&(best!=bg),best,z[b])
  return z
 if mode=='move':
  for i in idx:z[obs[i]]=bg
 for i in idx:
  m=obs[i];b=B.bbox(m);a=np.where(m,x,bg)[b];y0,x0=b[0].start,b[1].start;c=dom(x[m])
  if mode in ('stamp','transform'):place(z,B.basic(a,k),y0,x0,bg)
  elif mode=='move':place(z,a,y0+k[0],x0+k[1],bg)
  elif mode=='recolor':
   f,table=k;z[m]=table.get(int(g.properties(p)[f][i]),c)
  elif mode=='ray':
   dy,dx,stop=k
   for yy,xx in np.argwhere(m):
    yy+=dy;xx+=dx
    while 0<=yy<g.h and 0<=xx<g.w:
     if x[yy,xx]!=bg and stop:break
     if x[yy,xx]==bg:z[yy,xx]=c
     yy+=dy;xx+=dx
  elif mode=='box_color':z[b]=c
  elif mode=='outline_color':
   aa=np.ones(a.shape,bool);aa&=~nd.binary_erosion(aa);v=z[b];v[aa]=c
  elif mode=='fill_color':
   aa=nd.binary_fill_holes(a!=bg);v=z[b];v[aa]=c
 return z
def connect(g,p,rel,mode):
 obs=g.objects(p);x=g.x;bg=g.bg;z=x.copy()
 if len(obs)>30:return None
 xy=[np.rint(np.argwhere(m).mean(0)).astype(int) for m in obs];cs=[dom(x[m]) for m in obs]
 for i,j in combinations(range(len(obs)),2):
  a,b=xy[i],xy[j];dy,dx=b-a
  if rel in ('same','same_axis') and cs[i]!=cs[j]:continue
  if rel in ('axis','same_axis') and dx and dy:continue
  if rel=='diag' and abs(dx)!=abs(dy):continue
  if rel=='different' and cs[i]==cs[j]:continue
  n=max(abs(dy),abs(dx))+1;ys=np.rint(np.linspace(a[0],b[0],n)).astype(int);xs=np.rint(np.linspace(a[1],b[1],n)).astype(int);v=x[ys,xs]==bg
  if mode=='split':z[ys[v],xs[v]]=np.where(np.arange(n)<n/2,cs[i],cs[j])[v]
  else:z[ys[v],xs[v]]=cs[i] if mode=='first' else cs[j] if mode=='last' else mode
 return z
def nearest(g,metric,mask):
 x=g.x;bg=g.bg;a=x!=bg
 if not a.any():return x
 if metric=='euclidean':idx=nd.distance_transform_edt(~a,return_distances=False,return_indices=True)
 else:idx=nd.distance_transform_cdt(~a,metric=metric,return_distances=False,return_indices=True)
 q=x[tuple(idx)];d=nd.distance_transform_edt(~a);return np.where((~a)&(d<=mask),q,x)
def stripes(g,axis,mode):
 x=g.x if axis==1 else g.x.T;bg=g.bg;z=x.copy()
 for i,a in enumerate(x):
  ids=np.flatnonzero(a!=bg)
  if not len(ids):continue
  if mode=='fill':z[i]=dom(a[ids])
  elif mode=='span':z[i,ids[0]:ids[-1]+1]=dom(a[ids])
  elif mode=='first':z[i,:ids[0]]=a[ids[0]]
  elif mode=='last':z[i,ids[-1]+1:]=a[ids[-1]]
  elif mode=='gravity':z[i]=bg;z[i,-len(ids):]=a[ids]
  elif mode=='gravity_reverse':z[i]=bg;z[i,:len(ids)]=a[ids]
  elif mode=='between':
   for j,k in zip(ids[:-1],ids[1:]):
    if a[j]==a[k]:z[i,j:k+1]=a[j]
 return z if axis==1 else z.T
def solve(support,queries,oldrows):
 gs=[C.Scene(p['input']) for p in support];ys=[arr(p['output']) for p in support];qs=[C.Scene(x) for x in queries];g=gs[0];y=ys[0];same=g.x.shape==y.shape;out={key([arr(a) for a in r['pred']]):dict(r,feat=dict(r['feat'])) for r in oldrows};stats=Counter();add=Counter();hits=Counter()
 def run(kind,fn,args,cost):
  stats[kind]+=1;a=fn(g,*args)
  if not B.eq(a,y):return
  hits[kind]+=1
  if not all(B.eq(fn(t,*args),v) for t,v in zip(gs[1:],ys[1:])):return
  ps=[fn(t,*args) for t in qs]
  if any(p is None or p.ndim!=2 or not p.size or max(p.shape)>30 for p in ps):return
  k=key(ps)
  if k in out:return
  add[kind]+=1;out[k]=dict(pred=[arr(p).tolist() for p in ps],name=str(args),cost=cost,votes=1,feat=dict(kind=kind,cost=cost,supports=len(gs),log_votes=math.log(2)))
 for mode in ('repeat','tile','downsample'):
  for k in product(range(1,5),repeat=2):
   h,w=g.x.shape;a,b=k;sh=(h*a,w*b) if mode!='downsample' else (h//a,w//b)
   if sh==y.shape:run('expansion',expansion,(mode,k),4.)
 for mode,k in [('mirror_h',0),('mirror_h',1),('mirror_v',0),('mirror_v',1),('mirror4',0),('kron',0),('kron_color',0),('compress',0),('remove_blank',0),('crop_bg',0)]:run('expansion',expansion,(mode,k),4.)
 for axis in (0,1):
  for spec in [(axis,m,k) for m in ('equal','separator') for k in (2,3,4)]+[(axis,'solid',k) for k in colors(g.x)]:
   ps=panels(g,*spec)
   if ps is None or not any(a.shape==y.shape for a in ps):continue
   for bgm in (0,1,2):
    for op in ('pick_min','pick_max','overlay','overlay_rev','intersection_keep','exclusive_keep','union','intersection','xor','none','exact1','notall','diff','equal','different'):
     cs=colors(y) if op in ('union','intersection','xor','none','exact1','notall','diff','equal','different') else [0]
     for col in cs:
      for flip in ([0,4,5,2] if not op.startswith('pick') else [0]):run('panel',panelop,(spec,op,bgm,col,flip),4.5+.5*bool(flip))
 if same:
  for missing in ['bg']+colors(g.x):
   for ks in [(4,),(5,),(2,),(6,),(7,),(4,5),(5,4),(6,4,5),(2,6),(1,1,1)]:run('symmetry',symfill,(ks,missing),4+.4*len(ks))
  for metric,dist in product(('euclidean','taxicab','chessboard'),(1,2,3,4,30)):run('field_transport',nearest,(metric,dist),4.5)
  for ax,mode in product((0,1),('fill','span','first','last','gravity','gravity_reverse','between')):run('dynamics',stripes,(ax,mode),4.)
 for ax,missing,mode,p in product((0,1),['bg']+colors(g.x),('fill','crop'),(1,2)):run('periodic',period,(ax,missing,mode,p),5.)
 if same:
  parts=[p for p in C.PARTS if p[0] in ('fg','rare','common','colors','color_groups') or p[0] in colors(g.x)];sels=[('all','all'),('area','min'),('area','max')]
  for p in parts:
   o=g.objects(p)
   if not o or len(o)>40:continue
   # avoid expensive object completions/rays on many objects
   for sel in sels:
    modes=[('box_color',0),('outline_color',0),('fill_color',0)]+[(m,k) for m in ('stamp','transform') for k in range(1,8)]+[(m,k) for m in ('gravity','move') for k in ((0,1),(0,-1),(1,0),(-1,0))]
    if len(o)<=12:modes += [('complete',0),('complete',1)]+[('ray',(dy,dx,s)) for dy,dx in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(1,-1),(-1,1)) for s in (0,1)]
    for mode,k in modes:run('object_transport',obj,(p,sel,mode,k),5.5+.5*(sel[0]!='all'))
   if len(o)<=12:
    for rel,mode in product(('same','axis','same_axis','diag','different'),['first','last','split']+colors(y)):run('graph_rewrite',connect,(p,rel,mode),5.5)
  for p in parts:
   if not g.objects(p):continue
   for f in ('area','height','width','holes','degree','row_degree','col_degree','shape_freq','color_freq','color_count'):
    table={};ok=True
    for s,v in zip(gs,ys):
     if s.x.shape!=v.shape:ok=False;break
     for i,m in enumerate(s.objects(p)):
      u=np.unique(v[m]);t=int(s.properties(p)[f][i]);
      if len(u)!=1 or (t in table and table[t]!=int(u[0])):ok=False;break
      table[t]=int(u[0])
     if not ok:break
    if ok and 0<len(table)<=10:run('learned_object_map',obj,(p,('all','all'),'recolor',(f,table)),5+.3*len(table))
 return list(out.values()),dict(stats),dict(add),dict(hits)
def one(job):
 label,name,t,old=job;rows,stats,adds,hits=solve(t['train'],[p['input'] for p in t['test']],old['rows']);ys=[arr(p['output']) for p in t['test']]
 for r in rows:r['correct']=all(B.eq(arr(a),b) for a,b in zip(r['pred'],ys))
 return dict(split=label,task=name,rows=rows,stats=stats,added=adds,first_support_hits=hits)
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 z=zipfile.ZipFile(sys.argv[1]);tr,va,audit=B.split(z);old={r['task']:r for r in json.load(open('baseline_v02_records.json'))};start=time.time();records=[]
 jobs=[(label,n.split('/')[-1],json.loads(z.read(n)),old[n.split('/')[-1]]) for label,ns in [('validation',va),('train',tr)] for n in ns]
 with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','4'))) as ex:
  for i,r in enumerate(ex.map(one,jobs,chunksize=1)):
   records.append(r)
   if (i+1)%10==0:
    print(i+1,r['split'],'oracle',sum(any(a['correct'] for a in t['rows']) for t in records if t['split']==r['split']),'sec',round(time.time()-start,1),flush=True);json.dump(records,open('records_partial.json','w'))
 json.dump(records,open('records.json','w'));res=B.evaluate(records);json.dump(res,open('results.json','w'),indent=2);print(json.dumps(res,indent=2),flush=True)
