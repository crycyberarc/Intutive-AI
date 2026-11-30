"""ARC1 training-only fuzzy mask pilot. No evaluation answers read."""
import json,zipfile,sys,time,itertools
import numpy as np
from scipy import ndimage as nd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
ROLES=['fg','bg','rare','common']+list(range(10))
FIELDS=['seed','near','density','row','col','diag','anti','boundary','inside','box','size','fill','aspect','touch','entropy','mirror_h','mirror_v','rot180','border','diversity']
CATALOG=list(itertools.product(ROLES,FIELDS,(1,2,3),(.125,.25,.375,.5,.625,.75,.875,.99),(0,1)))
PILOT=[(r,f,s,t,p) for r in ROLES for f in FIELDS for s,t in ([(1,.25),(1,.5),(2,.5),(1,.75)] if f in ['near','density','row','col','size','entropy','diversity'] else [(1,.5)]) for p in (0,1)]
def bbox(a):
 i,j=np.where(a);return (slice(i.min(),i.max()+1),slice(j.min(),j.max()+1)) if len(i) else None
class Grid:
 def __init__(self,x):
  self.x=np.asarray(x,dtype=np.int8);self.h,self.w=self.x.shape;self.count=np.bincount(self.x.ravel(),minlength=10);self.bg=int(self.count.argmax());self.cache={};self.mc={}
 def seed(self,r):
  fg=np.flatnonzero(self.count);fg=fg[fg!=self.bg]
  if r=='fg':return self.x!=self.bg
  if r=='bg':return self.x==self.bg
  if r=='rare':return self.x==(fg[np.argmin(self.count[fg])] if len(fg) else self.bg)
  if r=='common':return self.x==(fg[np.argmax(self.count[fg])] if len(fg) else self.bg)
  return self.x==r
 def field(self,r,f,s):
  k=(r,f,s)
  if k in self.cache:return self.cache[k]
  a=self.seed(r);h,w=a.shape
  if f=='seed':v=a
  elif f=='near':v=np.exp(-nd.distance_transform_edt(~a)/s) if a.any() else np.zeros_like(a,float)
  elif f=='density':v=nd.uniform_filter(a.astype(float),2*s+1,mode='constant')
  elif f=='row':v=np.broadcast_to(a.mean(1)[:,None],a.shape)
  elif f=='col':v=np.broadcast_to(a.mean(0)[None,:],a.shape)
  elif f in ['diag','anti']:
   i,j=np.indices(a.shape);q=i-j+w-1 if f=='diag' else i+j;v=(np.bincount(q.ravel(),weights=a.ravel())/np.bincount(q.ravel()))[q]
  elif f=='boundary':v=a&~nd.binary_erosion(a,iterations=s)
  elif f=='inside':v=nd.binary_fill_holes(a)&~a
  elif f=='box':
   v=np.zeros_like(a);b=bbox(a)
   if b is not None:v[b]=1
  elif f in ['size','fill','aspect','touch']:
   lab,n=nd.label(a,nd.generate_binary_structure(2,1 if s==1 else 2));vv=np.zeros(n+1);sizes=np.bincount(lab.ravel(),minlength=n+1)
   for q,sl in enumerate(nd.find_objects(lab),1):
    hh=sl[0].stop-sl[0].start;ww=sl[1].stop-sl[1].start
    vv[q]={'size':sizes[q]/max(1,max(sizes[1:])), 'fill':sizes[q]/(hh*ww),'aspect':hh/(hh+ww),'touch':float(sl[0].start==0 or sl[1].start==0 or sl[0].stop==h or sl[1].stop==w)}[f]
   v=vv[lab]
  elif f=='entropy':
   p=nd.uniform_filter(a.astype(float),2*s+1,mode='nearest');v=-(p*np.log2(np.maximum(p,1e-10))+(1-p)*np.log2(np.maximum(1-p,1e-10)))
  elif f=='mirror_h':v=a[:,::-1]
  elif f=='mirror_v':v=a[::-1,:]
  elif f=='rot180':v=a[::-1,::-1]
  elif f=='border':
   i,j=np.indices(a.shape);d=np.minimum(np.minimum(i,h-1-i),np.minimum(j,w-1-j));v=a*d/max(1,d.max())
  elif f=='diversity':v=a*sum(nd.maximum_filter((self.x==c).astype(float),2*s+1) for c in np.flatnonzero(self.count))/10
  self.cache[k]=v;return v
 def mask(self,o):
  if o not in self.mc:
   r,f,s,t,p=o;a=self.field(r,f,s)>=t;self.mc[o]=~a if p else a
  return self.mc[o]
def render(g,o,act,c):
 a=g.mask(o);x=g.x
 if act=='paint':return np.where(a,c,x)
 if act=='keep':return np.where(a,x,g.bg)
 if act=='binary':return np.where(a,c,g.bg)
 b=bbox(a)
 if b is None:return None
 return x[b] if act=='crop' else np.where(a,x,g.bg)[b]
def eq(a,b):return a is not None and a.shape==b.shape and np.array_equal(a,b)
def basic(x,b):
 if b==0:return x
 if b<=3:return np.rot90(x,b)
 if b==4:return x[:,::-1]
 if b==5:return x[::-1,:]
 if b==6:return x.T
 if b==7:return x[::-1,::-1].T
 if b in [8,9]:return np.repeat(np.repeat(x,b-6,0),b-6,1)
 return np.tile(x,(b-8,b-8))
def solve(support,queries,ops=PILOT):
 gs=[Grid(p['input']) for p in support];ys=[np.array(p['output'],np.int8) for p in support];qs=[Grid(x) for x in queries];out={}
 def add(pred,feat,name,cost):
  if any(p is None or min(p.shape)==0 or max(p.shape)>30 for p in pred):return
  k=tuple((p.shape,p.astype(np.int8).tobytes()) for p in pred)
  if k not in out:out[k]=[pred,feat,name,cost,1]
  else:
   out[k][4]+=1
   if cost<out[k][3]:out[k][:4]=[pred,feat,name,cost]
 for b in range(12):
  xs=[basic(g.x,b) for g in gs]
  if all(eq(x,y) for x,y in zip(xs,ys)):add([basic(g.x,b) for g in qs],{'basic':str(b)},str(b),.5)
  if all(x.shape==y.shape for x,y in zip(xs,ys)):
   m={};ok=True
   for x,y in zip(xs,ys):
    for c in np.unique(x):
     v=np.unique(y[x==c]);
     if len(v)!=1 or (c in m and m[c]!=v[0]):ok=False;break
     m[c]=v[0]
    if not ok:break
   if ok:
    lut=np.arange(10,dtype=np.int8)
    for c,v in m.items():lut[c]=v
    add([lut[basic(g.x,b)] for g in qs],{'mapping':str(b)},'map'+str(b),1.5+.1*sum(c!=v for c,v in m.items()))
 g=gs[0];y=ys[0];same=g.x.shape==y.shape;diff=g.x!=y if same else None
 pc=np.unique(y[diff]) if same else [];bc=np.unique(y[y!=g.bg]) if same else []
 for o in ops:
  r,f,s,t,p=o;a=g.mask(o);acts=[]
  if same:
   acts=[('keep',None)]
   if len(pc)==1 and np.all(a[diff]):acts.append(('paint',int(pc[0])))
   if len(bc)==1:acts.append(('binary',int(bc[0])))
  if a.any():
   b=bbox(a)
   if (b[0].stop-b[0].start,b[1].stop-b[1].start)==y.shape:acts.extend([('crop',None),('crop_keep',None)])
  for act,c in acts:
   if not eq(render(g,o,act,c),y):continue
   if not all(eq(render(gg,o,act,c),yy) for gg,yy in zip(gs[1:],ys[1:])):continue
   cost=2+.5*(f!='seed')+.25*p+.3*isinstance(r,int)+.15*(s-1)+.2*(act in ['crop_keep','binary'])
   add([render(gg,o,act,c) for gg in qs],{'field':f,'role':str(r),'act':act,'polarity':p,'scale':s,'threshold':abs(t-.5)},str((o,act,c)),cost)
 add([g.x for g in qs],{'fallback':1},'fallback',10.)
 rows=[]
 for pred,feat,name,cost,votes in out.values():
  feat=dict(feat,cost=cost,log_votes=float(np.log1p(votes)),supports=len(gs));rows.append(dict(pred=[p.tolist() for p in pred],feat=feat,name=name,cost=cost,votes=votes))
 return rows

def split(z):
 ns=sorted(n for n in z.namelist() if '/data/training/' in n and n.endswith('.json'));assert len(ns)==400
 np.random.default_rng(20261125).shuffle(ns);return ns[:280],ns[280:360],ns[360:]
def metrics(ts,score):
 return [sum(any(t['rows'][i]['correct'] for i in np.argsort(-score(t),kind='stable')[:k]) for t in ts) for k in [1,2]]
def evaluate(records):
 tr=[t for t in records if t['split']=='train'];va=[t for t in records if t['split']=='validation'];v=DictVectorizer();rr=[r for t in tr for r in t['rows']];X=v.fit_transform([r['feat'] for r in rr]);y=[r['correct'] for r in rr];w=[1/len(t['rows']) for t in tr for r in t['rows']];res={}
 for C in [.03,.1,.3,1.]:
  m=LogisticRegression(C=C,solver='liblinear',max_iter=1000).fit(X,y,sample_weight=w);res[str(C)]={}
  for label,ts in [('train',tr),('validation',va)]:
   res[str(C)][label]={'n':len(ts),'oracle':sum(any(r['correct'] for r in t['rows']) for t in ts),'fixed':metrics(ts,lambda t:np.array([-r['cost'] for r in t['rows']])),'learned':metrics(ts,lambda t:m.decision_function(v.transform([r['feat'] for r in t['rows']]))),'mean_candidates':float(np.mean([len(t['rows']) for t in ts])),'parameters':int(m.coef_.size+1)}
 return res
if __name__=='__main__':
 z=zipfile.ZipFile(sys.argv[1]);tr,va,audit=split(z);records=[];start=time.time();print('Catalog',len(CATALOG),'Pilot',len(PILOT),flush=True)
 for label,ns in [('train',tr),('validation',va)]:
  for i,n in enumerate(ns):
   task=json.loads(z.read(n));rows=solve(task['train'],[p['input'] for p in task['test']]);targets=[np.array(p['output']) for p in task['test']]
   for r in rows:r['correct']=all(eq(np.array(a),b) for a,b in zip(r['pred'],targets))
   records.append(dict(split=label,task=n.split('/')[-1],rows=rows))
   if (i+1)%20==0:print(label,i+1,round(time.time()-start,1),flush=True)
 json.dump(records,open('records.json','w'));res=evaluate(records);json.dump(res,open('results.json','w'),indent=2);print(json.dumps(res,indent=2),flush=True)
