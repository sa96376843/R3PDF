"""Regenerate current paper figures from archived measurements and artwork."""
from pathlib import Path
import subprocess,sys,json,math
ROOT=Path(__file__).resolve().parent
for name in ['figures','components','qa']:(ROOT/name).mkdir(exist_ok=True)
for name in ['redraw_experiments.py','print_layout.py','draw_evidence_components.py','assemble_delivery.py']:
    subprocess.run([sys.executable,str(ROOT/'source'/name)],check=True)
expected=json.loads((ROOT/'expected/plotted_values.json').read_text())
actual=json.loads((ROOT/'qa/plotted_values.json').read_text())
def compare(a,b,path=''):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:compare(a[k],b[k],path+'/'+k)
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
    elif isinstance(a,(float,int)):
        assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12) or (math.isnan(a) and math.isnan(b)),path
    else:assert a==b,path
compare(expected,actual)
(ROOT/'qa/regeneration_verification.json').write_text(json.dumps({'plotted_values_match_archived':True,'new_training':False},indent=2))
print('PASS: all plotted values match archived measurements; nine figures regenerated.')
