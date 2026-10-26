"""Check archived files, parsed input evidence and measured results; no training."""
from pathlib import Path
import hashlib,sys,json,subprocess
ROOT=Path(__file__).resolve().parents[1]
checked=0
for line in (ROOT/'MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
    digest,rel=line.split(None,1);p=ROOT/rel.strip()
    assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==digest,rel
    checked+=1
print(f'PASS: {checked} archived file hashes.')
if '--hashes-only' in sys.argv:raise SystemExit(0)
import numpy as np
import pandas as pd
from run_experiments import load_data
names,X,M,y,raw=load_data()
assert raw.shape==(10023,33)
assert int(y.sum())==5555 and int((y==0).sum())==4468
inputs=ROOT/'plotting/inputs'
assert np.allclose(X.to_numpy(),pd.read_csv(inputs/'parsed_values.csv').to_numpy(),equal_nan=True)
assert np.array_equal(M.to_numpy(),pd.read_csv(inputs/'invalid_flags.csv').to_numpy())
assert np.array_equal(y,(pd.read_csv(inputs/'raw_records.csv')['Class']=='Malicious').astype(int))
for name in ['all_main.csv','all_attack.csv','ablation.csv','noise.csv','shift.csv','predictions_223.npz']:
    assert (inputs/name).read_bytes()==(ROOT/'results'/name).read_bytes(),name
subprocess.run([sys.executable,str(ROOT/'code/validate_results.py')],check=True)
print('PASS: original data parsing and figure inputs match the archived experiment results.')
