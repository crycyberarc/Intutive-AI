"""FAM v0.3b: sparse task-local models and continuous fuzzy algebra."""
import os,sys,json,time,zipfile,math
from collections import Counter
from itertools import product,combinations
import numpy as np
from scipy import ndimage as nd
from sklearn.tree import DecisionTreeClassifier
import base as B
import compose as C
import structural as S

def roles(g):return ['fg','bg','rare','common']+list(range(10))
def feats(g,kind):
 x=g.x;h,w=x.shape;bg=g.bg;rr,cc=np.indices(x.shape);fs=[]
 def put(a):fs.append(np.broadcast_to(a,x.shape).ravel().astype(np.float32))
 put(x)
 for a in (rr,cc,h-1-rr,w-1-cc,rr%2,cc%2,(rr+cc)%2,rr==cc,rr+cc==w-1,rr/max(1,h-1),cc/max(1,w-1)):put(a)
 for a in (x[:,::-1],x[::-1,:],x[::-1,::-1]):put(a)
 pad=np.pad(x,2,constant_values=10)
 for dy,dx in product(range(-1,2),repeat=2):
  if dy or dx:put(pad[2+dy:2+dy+h,2+dx:2+dx+w])
 for r in roles(g):
  a=g.seed(r);put(a)
  for k in (1,2):
   put(nd.uniform_filter(a.astype(float),2*k+1,mode='constant'))
  put(a.sum(0));put(a.sum(1)[:,None]);put(nd.binary_fill_holes(a)&~a)
  if a.any():
   d=nd.distance_transform_edt(~a);put(d);put(np.exp(-d))
  else:put(100);put(0)
 if kind=='objects':
  for p in [('colors',1,0),('colors',2,0),('fg',1,0),('fg',2,0),('color_groups',1,0)]:
   obs=g.objects(p);pr=g.properties(p)
   for f in ('area','height','width','density','holes','perimeter','sym_h','sym_v','shape_freq','color_freq','degree','row_degree','col_degree'):
    a=np.zeros_like(x,float)
    for i,m in enumerate(obs):a[m]=pr[f][i]
    put(a)
 return np.stack(fs,1)

def tileparts(g,mode,k):
 x=g.x;h,w=x.shape
 if mode=='equal':
  r,c=k
  if h%r or w%c:return None
  return [a for row in np.split(x,r,0) for a in np.split(row,c,1)]
 if mode=='sep':
  r,c=k
  if (h+1)%r or (w+1)%c:return None
  a=(h+1)//r-1;b=(w+1)//c-1
  if min(a,b)<=0:return None
  return [x[i*(a+1):i*(a+1)+a,j*(b+1):j*(b+1)+b] for i in range(r) for j in range(c)]
 return None

def select_tile(g,mode,k,rule):
 ps=tileparts(g,mode,k)
 if ps is None or len(ps)<2:return None
 if rule=='first':return ps[0]
 if rule=='last':return ps[-1]
 bg=g.bg;sh=[(p!=bg).tobytes() for p in ps];freq=Counter(sh)
 if rule=='unique':idx=min(range(len(ps)),key=lambda i:freq[sh[i]])
 elif rule=='common':idx=max(range(len(ps)),key=lambda i:freq[sh[i]])
 elif rule=='color_rare':
  cs=Counter(S.dom(p[p!=bg]) if np.any(p!=bg) else bg for p in ps);idx=min(range(len(ps)),key=lambda i:cs[S.dom(ps[i][ps[i]!=bg]) if np.any(ps[i]!=bg) else bg])
 elif rule=='max_color':idx=max(range(len(ps)),key=lambda i:len(np.unique(ps[i])))
 elif rule=='min_color':idx=min(range(len(ps)),key=lambda i:len(np.unique(ps[i])))
 elif rule=='max_fg':idx=max(range(len(ps)),key=lambda i:np.count_nonzero(ps[i]!=bg))
 else:idx=min(range(len(ps)),key=lambda i:np.count_nonzero(ps[i]!=bg))
 return ps[idx]

def choose_object(g,p,s,render):
 obs=g.objects(p);idx=g.select(p,s)
 if len(idx)!=1:return None
 m=obs[idx[0]];b=B.bbox(m);a=g.x[b] if render==0 else np.where(m,g.x,g.bg)[b];return a

def combine(a,b,op):
 if op=='prod':return a*b
 if op=='sum':return (a+b)/2
 if op=='or':return a+b-a*b
 if op=='diff':return np.abs(a-b)
 if op=='impl':return 1-a+a*b
 if op=='ratio':return a/(a+b+1e-7)

def solve(support,queries,oldrows):
 gs=[C.Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];qs=[C.Scene(x) for x in queries];g=gs[0];y=ys[0];same=all(t.x.shape==v.shape for t,v in zip(gs,ys));out={S.key([S.arr(a) for a in r['pred']]):dict(r,feat=dict(r['feat'])) for r in oldrows};stats=Counter();adds=Counter();hits=Counter()
 def add(kind,name,ps,cost,feat=None):
  if any(p is None or p.ndim!=2 or not p.size or max(p.shape)>30 or np.any((p<0)|(p>9)) for p in ps):return
  k=S.key(ps)
  if k in out:return
  adds[kind]+=1;out[k]=dict(pred=[S.arr(p).tolist() for p in ps],name=str(name),cost=cost,votes=1,feat=dict(kind=kind,cost=cost,supports=len(gs),log_votes=math.log(2),**(feat or {})))
 def check(kind,name,fun,cost):
  stats[kind]+=1
  if not B.eq(fun(g),y):return
  hits[kind]+=1
  if all(B.eq(fun(t),v) for t,v in zip(gs[1:],ys[1:])):add(kind,name,[fun(t) for t in qs],cost)
 def map_program(name,fun,cost):
  # Infer a global palette map for a typed grid-valued program.
  z=fun(g)
  if z is None:return
  for d in range(8):
   a=B.basic(z,d)
   if a.shape!=y.shape:continue
   stats['compose_map']+=1
   xs=[a]+[None if (q:=fun(t)) is None else B.basic(q,d) for t in gs[1:]]
   if any(a is None or a.shape!=v.shape for a,v in zip(xs,ys)):continue
   lut=np.arange(10,dtype=np.int8);known={};ok=True
   for a,v in zip(xs,ys):
    for c in S.colors(a):
     u=np.unique(v[a==c]);
     if len(u)!=1 or (c in known and known[c]!=int(u[0])):ok=False;break
     known[c]=int(u[0]);lut[c]=u[0]
    if not ok:break
   if not ok:continue
   hits['compose_map']+=1
   ps=[None if (a:=fun(t)) is None else lut[B.basic(a,d)] for t in qs]
   add('compose_map',(name,d,known),ps,cost+.2*(d!=0)+.3*sum(k!=v for k,v in known.items()))
 # Two-dimensional decomposition -> select -> symmetry -> recolor.
 for mode,k in product(('equal','sep'),product(range(1,5),repeat=2)):
  ps=tileparts(g,mode,k)
  if ps is None or len(ps)<2 or ps[0].shape not in (y.shape,y.shape[::-1]):continue
  for rule in ('first','last','unique','common','color_rare','max_color','min_color','max_fg','min_fg'):
   map_program((mode,k,rule),lambda t:select_tile(t,mode,k,rule),5.0)
  # Independently chosen panel foreground colors -> learned multivariate categorical map.
  if len(ps)<=4 and ps[0].shape==y.shape:
   for bgm in ('zero','global','raw'):
    def enc(t):
     ps=tileparts(t,mode,k)
     if ps is None:return None
     bg=0 if bgm=='zero' else t.bg;z=np.zeros(ps[0].shape,np.int32)
     for i,a in enumerate(ps):z+=(a.astype(np.int32) if bgm=='raw' else (a!=bg).astype(np.int32))*((10 if bgm=='raw' else 2)**i)
     return z
    table={};ok=True;stats['panel_map']+=1
    for t,v in zip(gs,ys):
     z=enc(t)
     if z is None or z.shape!=v.shape:ok=False;break
     for a in np.unique(z):
      u=np.unique(v[z==a]);
      if len(u)!=1 or (int(a) in table and table[int(a)]!=int(u[0])):ok=False;break
      table[int(a)]=int(u[0])
     if not ok:break
    if ok and len(table)<=16:
     def render(t):
      z=enc(t)
      if z is None:return None
      return np.vectorize(lambda a:table.get(int(a),t.bg),otypes=[np.int8])(z)
     add('panel_map',(mode,k,bgm,table),[render(t) for t in qs],5.+.25*len(table))
 for p in C.PARTS:
  if not g.objects(p):continue
  for s in [('all','all'),('area','max'),('area','min'),('shape_freq','min'),('shape_freq','max'),('holes','max'),('density','max'),('density','min')]:
   for render in (0,1):map_program((p,s,render),lambda t:choose_object(t,p,s,render),5.5)
 if same:
  # Sparse task-conditioned tree; weights are not permanent and exact support fit is mandatory.
  for kind in ('local','objects'):
   Xs=[feats(t,kind) for t in gs];X=np.concatenate(Xs);Y=np.concatenate([v.ravel() for v in ys]);Q=[feats(t,kind) for t in qs]
   for depth in (1,2,3,4,5):
    for crit in ('entropy','gini'):
     stats['local_tree']+=1;m=DecisionTreeClassifier(max_depth=depth,criterion=crit,min_samples_leaf=2,random_state=0).fit(X,Y)
     if not np.array_equal(m.predict(X),Y):continue
     # Hold out an entire demonstration to reject brittle local memorization.
     correct=0;total=0
     for i in range(len(gs)):
      if len(gs)<2:break
      tx=np.concatenate([a for j,a in enumerate(Xs) if i!=j]);ty=np.concatenate([v.ravel() for j,v in enumerate(ys) if i!=j]);mm=DecisionTreeClassifier(max_depth=depth,criterion=crit,min_samples_leaf=2,random_state=0).fit(tx,ty);correct+=int(np.array_equal(mm.predict(Xs[i]),ys[i].ravel()));total+=1
     if total and correct<max(1,total-1):continue
     add('local_tree',(kind,depth,crit,m.tree_.node_count,correct,total),[m.predict(a).reshape(t.x.shape) for a,t in zip(Q,qs)],6.+.18*m.tree_.node_count,{'lodo':correct/max(1,total),'nodes':int(m.tree_.node_count)})
  # Genuine fuzzy compositions: combine memberships before choosing a threshold.
  # Learn target mask from demonstrations, not queries. Select fields on first support only.
  fields=[(r,f,k) for r in roles(g) for f in ('seed','near','density','row','col','diag','anti','boundary','inside','box','size','fill','aspect','touch','entropy','mirror_h','mirror_v','rot180','border','diversity') for k in ((1,2) if f in ('near','density','size','entropy','diversity') else (1,))]
  for action in ('paint','binary'):
   diff=g.x!=y;cs=np.unique(y[diff]) if action=='paint' else np.unique(y[y!=g.bg]);
   if len(cs)!=1:continue
   col=int(cs[0]);targets=[(v==col)&(t.x!=col) if action=='paint' else v==col for t,v in zip(gs,ys)]
   if action=='paint' and not all(np.all((v==t.x)|(v==col)) for t,v in zip(gs,ys)):continue
   if action=='binary' and not all(np.all((v==t.bg)|(v==col)) for t,v in zip(gs,ys)):continue
   def fld(t,e):return np.clip(t.field(*e).astype(float),0,1)
   tar=targets[0].ravel();pool=[];seen=set()
   for e in fields:
    a=fld(g,e);k=np.round(a,5).tobytes()
    if k in seen or a.min()==a.max():continue
    seen.add(k);v=a.ravel();p=v[tar].mean() if tar.any() else 0;q=v[~tar].mean() if (~tar).any() else 0;pool.append((abs(p-q),e))
   es=[e for _,e in sorted(pool,key=lambda a:-a[0])[:24]]
   for e,f in combinations(es,2):
    for op in ('prod','sum','or','diff','impl','ratio'):
     a=combine(fld(g,e),fld(g,f),op)
     for pol in (0,1):
      stats['fuzzy_compose']+=1;v=a if not pol else 1-a
      # In paint mode ignore cells already target color; exact threshold separation elsewhere.
      use=(g.x!=col) if action=='paint' else np.ones_like(g.x,bool);pos=targets[0]&use;neg=~targets[0]&use
      if not pos.any() or not neg.any():continue
      lo=v[neg].max();hi=v[pos].min()
      if hi<=lo+1e-7:continue
      # Intersect separation intervals over all supports.
      for t,tar in zip(gs[1:],targets[1:]):
       b=combine(fld(t,e),fld(t,f),op);b=b if not pol else 1-b;u=t.x!=col if action=='paint' else np.ones_like(t.x,bool);p=tar&u;n=~tar&u
       if p.any():hi=min(hi,b[p].min())
       if n.any():lo=max(lo,b[n].max())
       if hi<=lo+1e-7:break
      if hi<=lo+1e-7:continue
      th=(lo+hi)/2
      def render(t):
       a=combine(fld(t,e),fld(t,f),op);m=(a if not pol else 1-a)>=th;return np.where(m,col,t.x if action=='paint' else t.bg)
      check('fuzzy_compose',(e,f,op,pol,float(th),action,col),render,6.2)
 return list(out.values()),dict(stats),dict(adds),dict(hits)
def one(job):
 label,name,t,old=job;rows,stats,adds,hits=solve(t['train'],[p['input'] for p in t['test']],old['rows']);ys=[S.arr(p['output']) for p in t['test']]
 for r in rows:r['correct']=all(B.eq(S.arr(a),b) for a,b in zip(r['pred'],ys))
 return dict(split=label,task=name,rows=rows,stats=stats,added=adds,first_support_hits=hits)
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 z=zipfile.ZipFile(sys.argv[1]);tr,va,audit=B.split(z);old={r['task']:r for r in json.load(open('records_structural.json'))};start=time.time();records=[]
 jobs=[(label,n.split('/')[-1],json.loads(z.read(n)),old[n.split('/')[-1]]) for label,ns in [('validation',va),('train',tr)] for n in ns]
 with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','4'))) as ex:
  for i,r in enumerate(ex.map(one,jobs,chunksize=1)):
   records.append(r)
   if (i+1)%10==0:print(i+1,r['split'],'oracle',sum(any(a['correct'] for a in t['rows']) for t in records if t['split']==r['split']),'sec',round(time.time()-start,1),flush=True);json.dump(records,open('learned_partial.json','w'))
 json.dump(records,open('records.json','w'));res=B.evaluate(records);json.dump(res,open('results.json','w'),indent=2);print(json.dumps(res,indent=2),flush=True)
