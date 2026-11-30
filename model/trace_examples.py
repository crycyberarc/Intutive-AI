"""Reconstruct the accepted program's intermediate arrays from archived candidates.
This is NOT a full historical search trace. Query labels are used only for final checking.
Run from any directory: python model/trace_examples.py [--rerun]
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import ast,json,sys, argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'model/frozen'))
import advanced as A, logic as L, functional as F, predict_v6

def arr(x):return np.asarray(x,dtype=np.int8)
def step(title,detail,array,kind='grid'):
 a=np.asarray(array)
 return dict(title=title,detail=detail,kind=kind,values=a.tolist())
def field(g,params):
 r,f,s,t,pol,act,c=params
 a=g.advanced(r,f,s); m=a>=t
 if pol:m=~m
 z=np.where(m,c,g.x) if act=='paint' else np.where(m,c if act=='binary' else g.x,g.bg)
 return a,m,z

def example(id, mode, title, description, row, task):
 params=ast.literal_eval(row['name']); frames=[]; bounds=[]
 for i,p in enumerate(task['train']):
  x,y=arr(p['input']),arr(p['output']);g=A.Scene(x)
  if mode=='field':
   r,f,s,t,pol,act,c=params; a,m,z=field(g,params)
   pos=x!=y;neg=y!=c
   lo=float(a[neg].max()) if neg.any() else -1.;hi=float(a[pos].min()) if pos.any() else 2.
   bounds.append(dict(demo=i+1,lo=lo,hi=hi,required=int(pos.sum()),forbidden=int(neg.sum())))
   ss=[step('Input grid','The observed input, before any transformation.',x),step('Required changes','D = 1[X ≠ Y]; these pixels must be painted.',pos,'mask'),step('Forbidden locations','Pixels whose demonstrated target is not colour 8 must not be painted.',neg,'mask'),step('Foreground seed','S = 1[X ≠ background], with background inferred from colour frequency.',g.seed(r),'mask'),step('Gaussian membership','A = GaussianBlur(S, σ=1); continuous field computed by SciPy with constant boundary.',a,'field'),step('Selected mask',f'A ≥ {t:.9f}. One threshold must satisfy the constraints of all demonstrations.',m,'mask'),step('Reconstructed output','Paint selected pixels azure (8); preserve everything else.',z),step('Known target','Demonstration only; compared for exact equality.',y)]
  elif mode=='logic':
   f=L.features(g);z=x.copy();ss=[step('Input grid','Decompose colours and geometry into structural features.',x),step('Required changes','Demonstration change mask; used to define positive coverage.',x!=y,'mask')]
   for c,clauses in params:
    for clause in clauses:
     for atom in clause:
      key,op,t=atom; v=f[key].reshape(x.shape)
      ss.append(step('Structural feature: '+str(key),f'The exact feature from logic.features; compare {op} {t:g}.',v,'scalar'))
     m=np.logical_and.reduce([L.evaluate(f,a) for a in clause]).reshape(x.shape);z[m]=c
     ss.append(step(f'Predicate → paint {c}',str(clause)+'; conjunction of all literals in this clause.',m,'mask'))
   ss.extend([step('Reconstructed output','All selected clauses applied; no contradictory writes.',z),step('Known target','Exact demonstration check.',y)])
  else:
   f=L.features(g); ge=F.generators(g);z=x.copy();ss=[step('Input grid','The source image contains grey placeholders and coloured row markers.',x),step('Required changes','Changed pixels define the positive coverage on demonstrations.',x!=y,'mask')]
   for k,rule in params:
    for atom in rule:
     key,op,t=atom;ss.append(step('Structural predicate input',f'{key} {op} {t:g}.',f[key].reshape(x.shape),'grid'))
    m=np.logical_and.reduce([L.evaluate(f,a) for a in rule]).reshape(x.shape) if rule else np.ones(x.shape,bool)
    v=ge[k].reshape(x.shape);z[m]=v[m]
    ss.extend([step('Predicate mask','Select the grey cells (colour 5).',m,'mask'),step('Colour generator',f'{k}: broadcast first non-background colour in each row. Value 10 means invalid/no source.',v),step('Conditional write','Write generator values only where the predicate holds.',z)])
   ss.append(step('Known target','Exact demonstration check.',y))
  assert np.array_equal(z,y),(id,i,'support reconstruction mismatch')
  frames.append(dict(label=f'Demonstration {i+1}',steps=ss,exact=True))
 for i,p in enumerate(task['test']):
  x=arr(p['input']);g=A.Scene(x);ss=[step('Unseen input','No query target is used in the transformation.',x)]
  if mode=='field':
   r,f,s,t,pol,act,c=params;a,m,z=field(g,params);ss.extend([step('Foreground seed','Same colour interpretation as demonstrations.',g.seed(r),'mask'),step('Gaussian membership','Same mathematical field and spatial scale.',a,'field'),step('Apply fitted threshold',f'A ≥ {t:.9f}; no refitting using query target.',m,'mask')])
  elif mode=='logic':
   f=L.features(g);z=x.copy()
   for c,clauses in params:
    for clause in clauses:
     for atom in clause: ss.append(step('Structural feature: '+str(atom[0]),str(atom),f[atom[0]].reshape(x.shape),'scalar'))
     m=np.logical_and.reduce([L.evaluate(f,a) for a in clause]).reshape(x.shape);z[m]=c;ss.append(step(f'Predicate → paint {c}',str(clause),m,'mask'))
  else:
   f=L.features(g);ge=F.generators(g);z=x.copy()
   for k,rule in params:
    m=np.logical_and.reduce([L.evaluate(f,a) for a in rule]).reshape(x.shape) if rule else np.ones(x.shape,bool);v=ge[k].reshape(x.shape);z[m]=v[m]
    ss.extend([step('Predicate mask','Same fitted structural predicate.',m,'mask'),step('Colour generator','Same row-first function evaluated on the unseen input.',v)])
  assert z.tolist()==row['pred'][i],(id,i,'archived output mismatch')
  ss.extend([step('Predicted output','Actual candidate output reproduced from the accepted rule.',z),step('Reference output (scoring only)','Ground truth revealed after prediction, not supplied to the solver.',arr(p['output']))]);assert z.tolist()==p['output']
  frames.append(dict(label=f'Unseen query {i+1}',steps=ss,exact=True))
 if mode=='field':
  lo=max(a['lo'] for a in bounds);hi=min(a['hi'] for a in bounds);t=params[3];assert lo<t<=hi
  catalog=[v for v in A.THRESHOLDS if lo<v<=hi]
  explanation=f'Global feasible interval ({lo:.9f}, {hi:.9f}]. Catalog thresholds inside: {catalog}. The accepted threshold is {t:.9f}. When the catalog contains none, the implementation fits the midpoint of the clipped feasible interval.'
 elif mode=='logic':explanation='Each colour is a compact disjunction of conjunctions. The three selected literals are supported across at least two demonstrations, cover required changes with no forbidden writes, and cost 7.5 + 0.25 × 3 = 8.25.'
 else:explanation='A generator and predicate are paired. The generator is the first foreground colour in a row; the predicate selects grey (5). One rule and one literal cost 7.7 + 0.25 + 0.10 = 8.05.'
 return dict(id=id,title=title,mode=mode,description=description,program=row['name'],cost=row['cost'],bounds=bounds,explanation=explanation,frames=frames,provenance='Exact accepted-rule reconstruction from frozen v0.6 source and archived public candidate records; not a full search trace. Query reference used only for scoring.')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--rerun',action='store_true');ap.add_argument('--output',type=Path);a=ap.parse_args()
 records={r['task']:r for r in json.loads((ROOT/'results/archived/public_v06/records.json').read_text())};examples=[]
 for id,mode,title,desc in [('e88171ec','field','Continuous fields → exact geometry','Infer a Gaussian membership field and an admissible threshold from multiple demonstrations.'),('21f83797','logic','Multiple abstractions → logical rules','Use bounding-box edges and row/column counts to synthesize three structural predicates.'),('c7d4e6ad','function','Predicate + function → colour transfer','Select placeholder pixels and derive their new colour from a row-specific structural source.')]:
  t=json.loads((ROOT/'data/evaluation'/f'{id}.json').read_text());rec=records[id];row=rec['rows'][0];assert row['correct']
  e=example(id,mode,title,desc,row,t);e['archived_candidates']=[{k:r[k] for k in ('name','cost','correct')} for r in rec['rows']];e['fresh_solver_verified']=False
  if a.rerun:
   rows=predict_v6.predict({'train':t['train'],'test':[{'input':p['input']} for p in t['test']]},all_candidates=True)
   assert [(x['name'],x['cost'],x['pred']) for x in rows]==[(x['name'],x['cost'],x['pred']) for x in rec['rows']],id
   assert rows[0]['pred'] == [frame['steps'][-2]['values'] for frame in e['frames'] if frame['label'].startswith('Unseen query')],id
   e['fresh_solver_verified']=True
  examples.append(e);print(id,'exact reconstruction',len(e['frames']),'frames',flush=True)
 expected=json.loads((ROOT/'examples/reconstructed_arrays.json').read_text())
 for actual, stored in zip(examples, expected, strict=True):
  assert {k:v for k,v in actual.items() if k!='fresh_solver_verified'} == {k:v for k,v in stored.items() if k!='fresh_solver_verified'},actual['id']
 if a.output:
  a.output.write_text(json.dumps(examples,indent=2,allow_nan=False)+'\n',encoding='utf-8')
if __name__=='__main__':main()
