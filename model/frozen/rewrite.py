"""FAM v0.3c: task-local object rule induction and template transfer."""
import os,sys,json,time,zipfile,math
from collections import Counter
from itertools import product,combinations
import numpy as np
from scipy import ndimage as nd
import base as B
import compose as C
import structural as S

def shapeop(a,mode):
 h,w=a.shape
 if mode=='id':return a
 if mode=='full':return np.ones_like(a)
 if mode=='outline':return ~nd.binary_erosion(np.ones_like(a))
 if mode=='fill':return nd.binary_fill_holes(a)
 if mode=='holes':return nd.binary_fill_holes(a)&~a
 if mode=='boundary':return a&~nd.binary_erosion(a)
 if mode=='erode':return nd.binary_erosion(a)
 if mode=='empty':return np.zeros_like(a)
 if mode=='cross':
  m=np.zeros_like(a);m[(h-1)//2,:]=1;m[:,(w-1)//2]=1;return m
 if mode=='center':
  m=np.zeros_like(a);m[(h-1)//2,(w-1)//2]=1;return m
 if mode=='diag':
  m=np.zeros_like(a);i=np.arange(min(h,w));m[i,i]=1;return m
 if mode=='antidiag':
  m=np.zeros_like(a);i=np.arange(min(h,w));m[i,w-1-i]=1;return m
 if mode=='invert':return ~a
 if mode=='mirror_h':return a[:,::-1]
 if mode=='mirror_v':return a[::-1,:]
 if mode=='rot180':return a[::-1,::-1]
 if mode=='transpose' and h==w:return a.T
 return None
MODES=('id','full','outline','fill','holes','boundary','erode','empty','cross','center','diag','antidiag','invert','mirror_h','mirror_v','rot180','transpose')
def fkey(g,p,i,feat):
 if feat=='always':return 0
 if feat=='color':return S.dom(g.x[g.objects(p)[i]])
 if feat=='shape':
  m=g.objects(p)[i];a=m[B.bbox(m)];return a.shape,a.tobytes().hex()
 if feat.endswith('_bool'):return int(g.properties(p)[feat[:-5]][i]>0)
 if feat.endswith('_rank'):
  v=g.properties(p)[feat[:-5]];return int(v[i]==v.min())+2*int(v[i]==v.max())
 v=g.properties(p)[feat][i];return round(float(v),5)
def rule_render(g,p,feat,table):
 x=g.x;z=x.copy();bg=g.bg;obs=g.objects(p)
 for i,m in enumerate(obs):
  b=B.bbox(m);a=m[b];k=fkey(g,p,i,feat);mode,col=table.get(k,('id','original'))
  if mode=='id' and col=='original':continue
  v=shapeop(a,mode)
  if v is None:return None
  q=z[b];q[a]=bg;c=S.dom(x[m]) if col=='original' else col;q[v]=c
 return z

def template(g,p,selector,anchor,origin,keep,orient):
 obs=g.objects(p);idx=g.select(p,selector)
 if len(idx)!=1:return None
 m=obs[idx[0]];b=B.bbox(m);x=g.x;bg=g.bg;t=np.where(m,x,bg)[b];t=B.basic(t,orient)
 if max(t.shape)>15 or t.size<2:return None
 a=g.seed(anchor)&~m;loc=np.argwhere(a)
 if not len(loc) or len(loc)>30:return None
 z=x.copy() if keep else np.full_like(x,bg);z[a]=bg
 if origin=='center':off=((t.shape[0]-1)//2,(t.shape[1]-1)//2)
 elif origin=='nonzero':off=tuple(np.argwhere(t!=bg)[0]) if np.any(t!=bg) else (0,0)
 else:off=origin
 for yy,xx in loc:S.place(z,t,yy-off[0],xx-off[1],bg)
 return z

def rects(g,p,rel,col,mode):
 x=g.x;z=x.copy();obs=g.objects(p);bg=g.bg
 if len(obs)>20:return None
 boxes=[B.bbox(m) for m in obs];cs=[S.dom(x[m]) for m in obs]
 for i,j in combinations(range(len(obs)),2):
  a,b=boxes[i],boxes[j];r=max(a[0].start,b[0].start);R=min(a[0].stop,b[0].stop);c=max(a[1].start,b[1].start);D=min(a[1].stop,b[1].stop)
  if rel=='same' and cs[i]!=cs[j]:continue
  if rel=='diff' and cs[i]==cs[j]:continue
  if r<R:
   l=min(a[1].stop,b[1].stop);u=max(a[1].start,b[1].start)
   if l<u:q=z[r:R,l:u];q[q==bg]=cs[i] if col=='first' else col
  if c<D:
   l=min(a[0].stop,b[0].stop);u=max(a[0].start,b[0].start)
   if l<u:q=z[l:u,c:D];q[q==bg]=cs[i] if col=='first' else col
 return z

def solve(support,queries,oldrows):
 gs=[C.Scene(p['input']) for p in support];ys=[S.arr(p['output']) for p in support];qs=[C.Scene(x) for x in queries];g=gs[0];y=ys[0];same=all(t.x.shape==v.shape for t,v in zip(gs,ys));out={S.key([S.arr(a) for a in r['pred']]):dict(r,feat=dict(r['feat'])) for r in oldrows};stats=Counter();adds=Counter();hits=Counter()
 def check(kind,name,fun,cost):
  stats[kind]+=1
  if not B.eq(fun(g),y):return
  hits[kind]+=1
  if not all(B.eq(fun(t),v) for t,v in zip(gs[1:],ys[1:])):return
  ps=[fun(t) for t in qs]
  if any(p is None or p.ndim!=2 or not p.size or max(p.shape)>30 for p in ps):return
  k=S.key(ps)
  if k in out:return
  adds[kind]+=1;out[k]=dict(pred=[S.arr(p).tolist() for p in ps],name=str(name),cost=cost,votes=1,feat=dict(kind=kind,cost=cost,supports=len(gs),log_votes=math.log(2)))
 if same:
  parts=[p for p in C.PARTS if p[0] in ('fg','rare','common','colors','color_groups') or p[0] in S.colors(g.x)]
  for p in parts:
   obs=g.objects(p)
   if not obs or len(obs)>40:continue
   # Infer possible local rewrite rules from all demonstrated object output patches.
   data=[];valid=True
   for t,v in zip(gs,ys):
    o=t.objects(p);covered=np.zeros_like(t.x,bool)
    for i,m in enumerate(o):
     b=B.bbox(m)
     if covered[b].any():valid=False;break
     covered[b]=1;a=m[b];orig=t.x[b];target=v[b];bg=t.bg;opts=[]
     if np.array_equal(orig,target):opts.append(('id','original'))
     for mode in MODES:
      u=shapeop(a,mode)
      if u is None:continue
      for col in ['original']+S.colors(target):
       z=orig.copy();z[a]=bg;z[u]=S.dom(t.x[m]) if col=='original' else col
       if np.array_equal(z,target):opts.append((mode,col))
     if not opts:valid=False;break
     data.append((t,i,set(opts)))
    if not valid or not np.array_equal(t.x[~covered],v[~covered]):valid=False;break
   if valid and data:
    for feat in ('always','color','area','height','width','holes','holes_bool','area_rank','density','density_rank','shape_freq','color_freq','degree','degree_rank','sym_h','sym_v','shape'):
     table={};ok=True
     for t,i,opts in data:
      k=fkey(t,p,i,feat);table[k]=table[k]&opts if k in table else opts.copy()
      if not table[k]:ok=False;break
     if not ok or len(table)>6:continue
     def rank(q):return (q!=('id','original'),MODES.index(q[0]),q[1]!='original',str(q[1]))
     rules={k:min(v,key=rank) for k,v in table.items()};cost=5.8+.45*len(rules)+.2*(feat=='shape')
     check('object_rule',(p,feat,rules),lambda t:rule_render(t,p,feat,rules),cost)
   if len(obs)<=12:
    for rel,col in product(('same','diff','all'),['first']+S.colors(y)):check('relation_fill',(p,rel,col),lambda t:rects(t,p,rel,col,0),5.8)
   # Template transfer from a selected object onto a distinct collection of anchor pixels.
   if len(obs)<=15:
    for sel in [('area','max'),('area','min'),('all','all'),('shape_freq','min')]:
     idx=g.select(p,sel)
     if len(idx)!=1:continue
     m=obs[idx[0]];b=B.bbox(m);h=b[0].stop-b[0].start;w=b[1].stop-b[1].start
     if h*w<2 or max(h,w)>15:continue
     for anchor in ['rare','common']+S.colors(g.x):
      aa=g.seed(anchor)&~m
      if not 0<aa.sum()<=12:continue
      for origin in ['center','nonzero',(0,0),(0,1),(1,0),(1,1),(h-1,w-1)]:
       for keep in (True,False):
        for orient in (0,2,4,5):check('template_transfer',(p,sel,anchor,origin,keep,orient),lambda t:template(t,p,sel,anchor,origin,keep,orient),6.5+.4*(orient!=0))
 return list(out.values()),dict(stats),dict(adds),dict(hits)
def one(job):
 label,name,t,old=job;rows,stats,adds,hits=solve(t['train'],[p['input'] for p in t['test']],old['rows']);ys=[S.arr(p['output']) for p in t['test']]
 for r in rows:r['correct']=all(B.eq(S.arr(a),b) for a,b in zip(r['pred'],ys))
 return dict(split=label,task=name,rows=rows,stats=stats,added=adds,first_support_hits=hits)
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 z=zipfile.ZipFile(sys.argv[1]);tr,va,audit=B.split(z);old={r['task']:r for r in json.load(open('records_learned.json'))};start=time.time();records=[]
 jobs=[(label,n.split('/')[-1],json.loads(z.read(n)),old[n.split('/')[-1]]) for label,ns in [('validation',va),('train',tr)] for n in ns]
 with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','4'))) as ex:
  for i,r in enumerate(ex.map(one,jobs,chunksize=1)):
   records.append(r)
   if (i+1)%10==0:print(i+1,r['split'],'oracle',sum(any(a['correct'] for a in t['rows']) for t in records if t['split']==r['split']),'sec',round(time.time()-start,1),flush=True);json.dump(records,open('rewrite_partial.json','w'))
 json.dump(records,open('records.json','w'));res=B.evaluate(records);json.dump(res,open('results.json','w'),indent=2);print(json.dumps(res,indent=2),flush=True)
