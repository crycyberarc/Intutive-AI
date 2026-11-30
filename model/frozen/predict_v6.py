"""Frozen FAM v0.6 candidate cascade. Query outputs are ignored."""
import argparse,json
import predict_v5,stencil,logic,induction,region,functional
STAGES=((stencil,'stencil'),(stencil,'context'),(logic,'logic'),(induction,'template'),(region,'region'),(functional,'functional'))
def predict(task,all_candidates=False):
    support=task['train'];queries=[p['input'] for p in task['test']]
    rows=predict_v5.predict(task,recursive=False,all_candidates=True)
    for mod,stage in STAGES:
        if any(r['name']!='fallback' for r in rows):break
        rows,*_=mod.solve(support,queries,rows,stage)
    rows=sorted(rows,key=lambda r:r['cost'])
    return rows if all_candidates else rows[:2]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('--all-candidates',action='store_true');a=p.parse_args();print(json.dumps(predict(json.load(open(a.task)),a.all_candidates),indent=2))
