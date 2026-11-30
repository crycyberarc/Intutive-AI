"""Uncached standalone FAM v0.5. Only demonstration outputs are used."""
import argparse,json
import base,compose,structural,learned,advanced,higher,multicolor,algebra,general,morphisms,relations,search

def predict(task,recursive=False,all_candidates=False):
    support=task['train'];queries=[p['input'] for p in task['test']]
    rows=base.solve(support,queries)
    for mod in (compose,structural,learned,advanced,higher,multicolor,algebra):
        rows,*_=mod.solve(support,queries,rows)
    for mod,stage in ((general,'quotient'),(general,'cover'),(morphisms,'frames'),(relations,'relations')):
        rows,*_=mod.solve(support,queries,rows,stage)
    if recursive:rows,*_=search.solve(support,queries,rows)
    rows=sorted(rows,key=lambda r:r['cost'])
    return rows if all_candidates else rows[:2]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('--recursive',action='store_true');p.add_argument('--all-candidates',action='store_true');a=p.parse_args();print(json.dumps(predict(json.load(open(a.task)),a.recursive,a.all_candidates),indent=2))
