"""Portable fresh benchmark. Archived evidence is never overwritten.
python model/benchmark.py --split evaluation --workers 4
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse, json, hashlib, sys, time, platform, statistics, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'model/frozen'))
import predict_v6, numpy as np, scipy, sklearn

def memory_mib():
 try:
  import resource
  return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
 except ImportError:
  try:
   import ctypes
   from ctypes import wintypes
   class PMC(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(k,ctypes.c_size_t) for k in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
   p=PMC();p.cb=ctypes.sizeof(p);ctypes.windll.kernel32.GetCurrentProcess.restype=wintypes.HANDLE
   ok=ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(p),p.cb)
   return p.PeakWorkingSetSize/(1024**2) if ok else None
  except Exception:return None

def solve(job):
 id,t=job;w=time.perf_counter();c=time.process_time()
 try:
  rows=predict_v6.predict(t,all_candidates=True);err=None
 except Exception:rows=[];err=traceback.format_exc()
 return dict(task=id,rows=rows,seconds=time.perf_counter()-w,cpu_seconds=time.process_time()-c,peak_worker_rss_mib=memory_mib(),error=err)

def summary(xs):
 a=np.asarray(xs);return {**{k:float(v) for k,v in zip(('min','median','p90','p95','p99','max'),np.percentile(a,[0,50,90,95,99,100]))},'mean':float(a.mean()),'total':float(a.sum())}

def main():
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['training','validation','audit','evaluation'],required=True);p.add_argument('--workers',type=int,default=1);p.add_argument('--limit',type=int);a=p.parse_args();assert a.workers>0 and (a.limit is None or a.limit>0)
 expected={k:v for k,v in json.loads((ROOT/'model/frozen/sha256.json').read_text()).items() if k.endswith('.py')};assert all(hashlib.sha256((ROOT/'model/frozen'/n).read_bytes()).hexdigest()==v for n,v in expected.items()),'Frozen source mismatch'
 files=sorted((ROOT/'data'/a.split).glob('*.json'))[:a.limit];assert files
 jobs=[]
 for f in files:
  t=json.loads(f.read_text());jobs.append((f.stem,{'train':t['train'],'test':[{'input':v['input']} for v in t['test']]}))
 output=ROOT/'results/fresh'/f'{a.split}_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")}' ;output.mkdir(parents=True)
 start=time.perf_counter();rs=[]
 with (output/'predictions.jsonl').open('w') as out:
  if a.workers==1:
   for i,r in enumerate(map(solve,jobs),1):
    rs.append(r);out.write(json.dumps(r)+'\n');out.flush();print(f'{i}/{len(jobs)}',flush=True)
  else:
   with ProcessPoolExecutor(max_workers=a.workers) as ex:
    for i,f in enumerate(as_completed([ex.submit(solve,j) for j in jobs]),1):
     r=f.result();rs.append(r);out.write(json.dumps(r)+'\n');out.flush();print(f'{i}/{len(jobs)}',flush=True)
 elapsed=time.perf_counter()-start;rs.sort(key=lambda r:r['task'])
 # Only here compare query outputs. They were never passed to workers.
 targets={f.stem:[q['output'] for q in json.loads(f.read_text())['test']] for f in files}
 grid1=grid2=0
 for r in rs:
  ys=targets[r['task']];rows=r['rows']
  for z in rows:z['correct']=z['pred']==ys
  for n,key in [(1,'top1'),(2,'top2'),(len(rows),'oracle')]:r[key]=any(z['correct'] for z in rows[:n])
  grid1+=sum(any(z['pred'][i]==y for z in rows[:1]) for i,y in enumerate(ys));grid2+=sum(any(z['pred'][i]==y for z in rows[:2]) for i,y in enumerate(ys))
  r['fallback_only']=len(rows)==1 and rows[0]['name']=='fallback'
 result={'split':a.split,'tasks':len(rs),'full_split':a.limit is None,'workers':a.workers,'top1':sum(r['top1'] for r in rs),'top2':sum(r['top2'] for r in rs),'oracle':sum(r['oracle'] for r in rs),'fallback_only':sum(r['fallback_only'] for r in rs),'query_grids':sum(map(len,targets.values())),'grid_top1':grid1,'grid_top2':grid2,'errors':sum(r['error'] is not None for r in rs),'wall_seconds':elapsed,'latency':summary([r['seconds'] for r in rs]),'cpu':summary([r['cpu_seconds'] for r in rs]),'peak_worker_rss_mib':max([r['peak_worker_rss_mib'] for r in rs if r['peak_worker_rss_mib'] is not None],default=None),'environment':dict(cpu=platform.processor(),platform=platform.platform(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),'model_sha256':expected}
 (output/'records.json').write_text(json.dumps(rs));(output/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('Saved:',output)
if __name__=='__main__':main()
