"""FAM v0.2: typed object-set, graph-relation and fuzzy-mask compositions."""
import numpy as np
from scipy import ndimage as nd
from itertools import combinations,product
from collections import Counter
import base as B
import json,sys,time,zipfile,math,os
ROLES=['fg','rare','common']+list(range(10))
PARTS=[(r,k,gap) for r in ROLES for k,gap in [(1,0),(2,0),(1,1)]]+[('colors',1,0),('colors',2,0),('color_groups',1,0)]
FEATURES=['area','height','width','density','holes','perimeter','sym_h','sym_v','top','left','bottom','right','center','degree','nearest','shape_freq','color_freq','row_degree','col_degree','color_count']
SEL=[('all','all')]+[(f,d) for f in FEATURES for d in ('min','max')]+[('holes','positive'),('degree','zero'),('sym_h','one'),('sym_v','one')]
TRANS=['box','outline','fill','holes','boundary','center','dilate','mirror_h','mirror_v','rot180']
FIELD=[('field',o) for o in B.PILOT if o[-1]==0]
PRIMS=FIELD+[('obj',p,s,'id') for p in PARTS for s in SEL]+[('obj',p,s,t) for p in PARTS for s in SEL if s[0] in ('all','area','density','holes','shape_freq','color_freq') for t in TRANS]+[('rel',p,r,t) for p in PARTS[-3:]+PARTS[:2] for r,t in product(('row','col','aligned','diag','size','near','all'),('objects','line','box'))]

def obj_transform(m,t):
 b=B.bbox(m);z=np.zeros_like(m);a=m[b]
 if t=='box':z[b]=1
 elif t=='outline':z[b]=~nd.binary_erosion(np.ones_like(a))
 elif t=='fill':z[b]=nd.binary_fill_holes(a)
 elif t=='holes':z[b]=nd.binary_fill_holes(a)&~a
 elif t=='boundary':z[b]=a&~nd.binary_erosion(a)
 elif t=='dilate':z=nd.binary_dilation(m)
 elif t=='mirror_h':z[b]=a[:,::-1]
 elif t=='mirror_v':z[b]=a[::-1,:]
 elif t=='rot180':z[b]=a[::-1,::-1]
 elif t=='center':y,x=np.rint(np.argwhere(m).mean(0)).astype(int);z[y,x]=1
 return z
class Scene(B.Grid):
 def __init__(self,x):super().__init__(x);self.parts={};self.stats={};self.masks={};self.transforms={};self.selections={}
 def objects(self,p):
  if p in self.parts:return self.parts[p]
  r,k,gap=p;st=nd.generate_binary_structure(2,k)
  seeds=[self.x==c for c in np.flatnonzero(self.count) if c!=self.bg] if r in ('colors','color_groups') else [self.seed(r)]
  obs=[]
  for a in seeds:
   if not a.any():continue
   if r=='color_groups':obs.append(a);continue
   lab,n=nd.label(nd.binary_dilation(a,st) if gap else a,st)
   obs.extend((lab==i)&a for i in range(1,n+1) if np.any((lab==i)&a))
  self.parts[p]=obs;return obs
 def properties(self,p):
  if p in self.stats:return self.stats[p]
  obs=self.objects(p);n=len(obs);s={f:np.zeros(n,float) for f in FEATURES}
  if not n:self.stats[p]=s;return s
  shapes=[];colors=[];centers=[];boxes=[]
  for i,m in enumerate(obs):
   b=B.bbox(m);a=m[b];h,w=a.shape;y,x=np.argwhere(m).mean(0);col=tuple(np.unique(self.x[m]).tolist());shapes.append((a.shape,a.tobytes()));colors.append(col);centers.append((y,x));boxes.append((b[0].start,b[0].stop,b[1].start,b[1].stop))
   vals=dict(area=m.sum(),height=h,width=w,density=a.mean(),holes=(nd.binary_fill_holes(a)&~a).sum(),perimeter=(a&~nd.binary_erosion(a)).sum(),sym_h=(a==a[:,::-1]).mean(),sym_v=(a==a[::-1,:]).mean(),top=b[0].start,left=b[1].start,bottom=b[0].stop,right=b[1].stop,center=np.hypot(y-(self.h-1)/2,x-(self.w-1)/2),color_count=len(col))
   for f,v in vals.items():s[f][i]=v
  sf=Counter(shapes);cf=Counter(colors);s['shape_freq']=np.array([sf[a] for a in shapes]);s['color_freq']=np.array([cf[a] for a in colors]);c=np.array(centers);bs=np.array(boxes);dist=np.abs(c[:,None,:]-c[None,:,:]).sum(-1);np.fill_diagonal(dist,np.inf);s['nearest']=dist.min(1) if n>1 else np.zeros(n);s['degree']=(dist<=3).sum(1);s['row_degree']=((bs[:,None,0]<bs[None,:,1])&(bs[:,None,1]>bs[None,:,0])).sum(1)-1;s['col_degree']=((bs[:,None,2]<bs[None,:,3])&(bs[:,None,3]>bs[None,:,2])).sum(1)-1
  self.stats[p]=s;return s
 def select(self,p,sel):
  key=p,sel
  if key in self.selections:return self.selections[key]
  obs=self.objects(p);f,d=sel
  if f=='all' or not obs:idx=list(range(len(obs)))
  else:
   v=self.properties(p)[f];a=(v==v.min()) if d=='min' else (v==v.max()) if d=='max' else (v>0) if d=='positive' else (v==0) if d=='zero' else (v==1);idx=np.flatnonzero(a).tolist()
  self.selections[key]=idx;return idx
 def get(self,e):
  if e in self.masks:return self.masks[e]
  typ=e[0]
  if typ=='field':a=self.mask(e[1])
  elif typ=='obj':
   p,s,t=e[1:];a=np.zeros_like(self.x,bool);obs=self.objects(p);idx=self.select(p,s)
   for i in idx:
    if t=='id':a|=obs[i];continue
    k=p,i,t
    if k not in self.transforms:self.transforms[k]=obj_transform(obs[i],t)
    a|=self.transforms[k]
  elif typ in ('and','or','sub','xor'):
   u,v=self.get(e[1]),self.get(e[2]);a={'and':np.logical_and,'or':np.logical_or,'sub':lambda x,y:x&~y,'xor':np.logical_xor}[typ](u,v)
  elif typ=='rel':
   p,rel,t=e[1:];a=np.zeros_like(self.x,bool);obs=self.objects(p);s=self.properties(p);coords=[np.argwhere(m).mean(0).round().astype(int) for m in obs];bb=[B.bbox(m) for m in obs]
   if len(obs)<=35:
    for i,j in combinations(range(len(obs)),2):
     y,x=coords[i];v,u=coords[j];b,c=bb[i],bb[j]
     if rel=='row' and y!=v:continue
     if rel=='col' and x!=u:continue
     if rel=='aligned' and y!=v and x!=u:continue
     if rel=='diag' and abs(y-v)!=abs(x-u):continue
     if rel=='size' and s['area'][i]!=s['area'][j]:continue
     if rel=='near' and abs(y-v)+abs(x-u)>3:continue
     if t=='objects':a|=obs[i]|obs[j]
     elif t=='box':a[min(b[0].start,c[0].start):max(b[0].stop,c[0].stop),min(b[1].start,c[1].start):max(b[1].stop,c[1].stop)]=1
     elif t=='line':
      n=max(abs(y-v),abs(x-u))+1;a[np.rint(np.linspace(y,v,n)).astype(int),np.rint(np.linspace(x,u,n)).astype(int)]=1
   if t=='line':a&=(self.x==self.bg)
  self.masks[e]=a;return a

def cost(e):
 if e[0]=='field':return 2.5+.3*isinstance(e[1][0],int)
 if e[0]=='obj':return 2.5+.3*isinstance(e[1][0],int)+.4*(e[1][2]>0)+.5*(e[2][0]!='all')+.5*(e[3]!='id')
 if e[0]=='rel':return 4.5
 return .7+cost(e[1])+cost(e[2])

def render(g,e,act,c):
 a=g.get(e);x=g.x
 if act=='paint':return np.where(a,c,x)
 if act=='paint_bg':return np.where(a&(x==g.bg),c,x)
 if act=='keep':return np.where(a,x,g.bg)
 if act=='binary':return np.where(a,c,g.bg)
 b=B.bbox(a)
 if b is None:return None
 z=x[b] if act=='crop_d4' else np.where(a,x,g.bg)[b]
 return B.basic(z,c)

def solve(support,queries,oldrows):
 gs=[Scene(p['input']) for p in support];ys=[np.array(p['output'],np.int8) for p in support];qs=[Scene(x) for x in queries];g=gs[0];y=ys[0];same=g.x.shape==y.shape
 out={};added=Counter();attempts=Counter()
 def key(pred):return tuple((p.shape,p.astype(np.int8).tobytes()) for p in pred)
 for r in oldrows:out[key([np.array(a,np.int8) for a in r['pred']])]=dict(r,feat=dict(r['feat']))
 def verify(fun,e,act,c,co,kind):
  attempts[kind]+=1
  if not all(B.eq(fun(gg),yy) for gg,yy in zip(gs[1:],ys[1:])):return
  pred=[fun(gg) for gg in qs]
  if any(a is None or not a.size or max(a.shape)>30 for a in pred):return
  k=key(pred);feat={'kind':kind,'act':act,'cost':co,'supports':len(gs),'log_votes':math.log(2)}
  if e[0]=='obj':feat.update(part=str(e[1][0]),selector=e[2][0],transform=e[3])
  if e[0]=='rel':feat.update(relation=e[2],transform=e[3])
  if k in out:
   r=out[k];r['votes']+=1;r['feat']['log_votes']=math.log1p(r['votes'])
   if co>=r['cost']:return
  else:added[kind]+=1
  out[k]=dict(pred=[a.tolist() for a in pred],feat=feat,name=str((e,act,c)),cost=co,votes=out[k]['votes'] if k in out else 1)
  out[k]['feat']['log_votes']=math.log1p(out[k]['votes'])
 diff=g.x!=y if same else None;pc=np.unique(y[diff]) if same else [];bc=np.unique(y[y!=g.bg]) if same else []
 def bits(a):return int.from_bytes(np.packbits(a).tobytes(),'little')
 if same:
  db=bits(diff);yb=bits(y!=g.bg);keepvalid=np.all((y==g.x)|(y==g.bg));keepreq=bits((y==g.x)&(g.x!=g.bg));forbid=bits((y!=g.x)&(g.x!=g.bg));paintallowed=bits((g.x==int(pc[0]))|diff) if len(pc)==1 else 0;bgneed=bits(g.x==g.bg)
 def viable(z):return (len(pc)==1 and db&~z==0 and z&~paintallowed==0) or (keepvalid and keepreq&~z==0 and forbid&z==0) or (len(bc)==1 and z==yb) or (len(pc)==1 and db&~bgneed==0 and z&bgneed==db)
 def try_mask(e,a,z=None):
  if not a.any():return
  kind=e[0];co=cost(e)
  if same:
   if z is None:z=bits(a)
   if len(pc)==1:
    c=int(pc[0]);
    if db&~z==0 and z&~paintallowed==0:verify(lambda q:render(q,e,'paint',c),e,'paint',c,co,kind)
    if db&~bgneed==0 and z&bgneed==db:verify(lambda q:render(q,e,'paint_bg',c),e,'paint_bg',c,co+.3,kind)
   if keepvalid and keepreq&~z==0 and forbid&z==0:verify(lambda q:render(q,e,'keep',None),e,'keep',None,co,kind)
   if len(bc)==1 and z==yb:
    c=int(bc[0]);verify(lambda q:render(q,e,'binary',c),e,'binary',c,co+.2,kind)
  else:
   b=B.bbox(a);h,w=b[0].stop-b[0].start,b[1].stop-b[1].start
   if (h,w) not in (y.shape,y.shape[::-1]):return
   for k in range(8):
    if B.eq(B.basic(g.x[b],k),y):verify(lambda q:render(q,e,'crop_d4',k),e,'crop_d4',k,co+.2+.2*(k!=0),kind)
    if B.eq(B.basic(np.where(a,g.x,g.bg)[b],k),y):verify(lambda q:render(q,e,'crop_keep_d4',k),e,'crop_keep_d4',k,co+.4+.2*(k!=0),kind)
 bank={};seen=set()
 # Cache equivalent (partition, selection, transformed mask) across all support and query inputs only when a rule actually matches first support.
 # For binary search use one low-cost representative per first-input mask; this is a heuristic, not exhaustive.
 for e in PRIMS:
  a=g.get(e);z=bits(a)
  if not z:continue
  if same and not viable(z):pass
  else:try_mask(e,a,z)
  if not a.all():
   old=bank.get(z)
   if old is None or cost(e)<cost(old[0]):bank[z]=(e,a)
 def relevance(item):
  e,a=item
  if same and diff.any():return (np.count_nonzero(a^diff)/a.size+.03*cost(e),cost(e))
  return (cost(e),abs(a.sum()-y.size))
 pool=sorted(bank.values(),key=relevance)[:80]
 if same:
  bb=[(e,bits(a)) for e,a in pool]
  for (e,u),(f,v) in combinations(bb,2):
   for t,z,ee,ff in [('and',u&v,e,f),('or',u|v,e,f),('xor',u^v,e,f),('sub',u&~v,e,f),('sub',v&~u,f,e)]:
    if z and viable(z):
     ex=(t,ee,ff);try_mask(ex,g.get(ex),z)
 else:
  for (e,a),(f,b) in combinations(pool[:20],2):
   for t,z in [('and',a&b),('or',a|b),('sub',a&~b)]:
    if z.any():try_mask((t,e,f),z)
 # Typed object-set -> output grid aggregation.
 for p in PARTS:
  for sel in [('all','all'),('area','min'),('area','max'),('shape_freq','min'),('shape_freq','max')]:
   for mode in ('count_h','count_v','count_square','palette_h','palette_v','shape_h','shape_v'):
    def fun(q,p=p,sel=sel,mode=mode):
     obs=q.objects(p);o=[obs[i] for i in q.select(p,sel)];n=len(o)
     if not n or n>30:return None
     if mode.startswith('count'):
      sh=(1,n) if mode=='count_h' else (n,1) if mode=='count_v' else (n,n)
      if q is g and sh!=y.shape:return None
      return np.full(sh,int(np.bincount(q.x[o[0]],minlength=10).argmax()),np.int8)
     if mode.startswith('palette'):
      sh=(1,n) if mode=='palette_h' else (n,1)
      if q is g and sh!=y.shape:return None
      return np.array([int(np.bincount(q.x[m],minlength=10).argmax()) for m in o],np.int8).reshape(sh)
     o=sorted(o,key=lambda m:(B.bbox(m)[0].start,B.bbox(m)[1].start));a=[q.x[B.bbox(m)] for m in o];axis=1 if mode=='shape_h' else 0
     if len({x.shape[1-axis] for x in a})>1:return None
     return np.concatenate(a,axis=axis)
    if B.eq(fun(g),y):verify(fun,('obj',p,sel,'id'),mode,None,4.5,'aggregate')
 return list(out.values()),dict(added),dict(attempts),len(bank)

def one(args):
 label,name,task,old=args;rows,added,attempts,bank=solve(task['train'],[p['input'] for p in task['test']],old);targets=[np.array(p['output']) for p in task['test']]
 for r in rows:r['correct']=all(B.eq(np.array(a),b) for a,b in zip(r['pred'],targets))
 return dict(split=label,task=name,rows=rows,added=added,attempts=attempts,unique_primitive_masks=bank)
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 z=zipfile.ZipFile(sys.argv[1]);tr,va,audit=B.split(z);old={r['task']:r['rows'] for r in json.load(open(sys.argv[2]))};start=time.time();records=[]
 print('primitive expressions',len(PRIMS),'partitions',len(PARTS),'selectors',len(SEL),flush=True)
 jobs=[(label,n.split('/')[-1],json.loads(z.read(n)),old[n.split('/')[-1]]) for label,ns in [('validation',va),('train',tr)] for n in ns]
 with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','4'))) as ex:
  for i,r in enumerate(ex.map(one,jobs,chunksize=1)):
   records.append(r)
   if (i+1)%10==0:
    print(i+1,r['split'],'oracle',sum(any(a['correct'] for a in t['rows']) for t in records if t['split']==r['split']),'seconds',round(time.time()-start,1),flush=True)
    json.dump(records,open('records_partial.json','w'))
 json.dump(records,open('records.json','w'));res=B.evaluate(records);json.dump(res,open('results.json','w'),indent=2);print(json.dumps(res,indent=2),flush=True)
