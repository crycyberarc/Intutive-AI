"""Generate reference catalogs from frozen source. Does not read ARC task data."""
import argparse,csv,itertools,sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parent / "model" / "frozen"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
OUT = parser.parse_args().output
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0,str(MODEL))
import base as B, compose as C, advanced as A, logic as L, functional as F, region as R, induction as I, general as G, stencil as J

def write(name,fields,rows):
 with (OUT/name).open('w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(fields);w.writerows(rows)
write('field_configurations_104720.csv',['id','role','family','scale','threshold_numerator','threshold_denominator','threshold','polarity','source'],((i,str(r),f,s,t,18,format(t/18,'.17g'),p,'base.py:Grid.field' if f in B.FIELDS else 'advanced.py:Scene.advanced') for i,(r,f,s,t,p) in enumerate(itertools.product(B.ROLES,A.FAMILIES,A.SCALES,range(1,18),(0,1)),1)))
pilot_set=set(B.PILOT)
write('original_13440.csv',['id','role','family','scale','threshold','polarity','pilot_selected'],((i,*o,o in pilot_set) for i,o in enumerate(B.CATALOG,1)))
write('pilot_1148.csv',['id','role','family','scale','threshold','polarity'],((i,*o) for i,o in enumerate(B.PILOT,1)))
write('primitive_expressions_7609.csv',['id','type','expression_python_tuple','source','static_cost'],((i,e[0],repr(e),'compose.py:Scene.get',C.cost(e)) for i,e in enumerate(C.PRIMS,1)))
write('object_partitions.csv',['id','role','connectivity','merge_via_dilation'],((i,*p) for i,p in enumerate(C.PARTS,1)))
write('object_selectors.csv',['id','property','test'],((i,*p) for i,p in enumerate(C.SEL,1)))
# Feature schemas are evaluated on a small artificial grid, not a benchmark task.
g=A.Scene([[0,0,1,0,0],[0,2,2,0,1],[0,0,0,0,1],[3,0,3,0,0],[0,0,0,0,0]])
write('logical_feature_keys.csv',['id','key','source'],((i,repr(k),'logic.py:features') for i,k in enumerate(L.features(g),1)))
write('functional_generator_keys.csv',['id','key','source'],((i,repr(k),'functional.py:generators') for i,k in enumerate(F.generators(g),1)))
write('region_feature_keys.csv',['id','key','source'],((i,repr(k),'region.py:properties') for i,k in enumerate(R.properties(g,(('all',0),('all',0)))[2][0],1)))
