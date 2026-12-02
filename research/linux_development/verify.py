"""Verify v2 against the saved pilot and recompute decisions from clip scores."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score

base=Path(__file__).resolve().parent
def read(p):
    with (base/p).open() as f:
        return list(csv.DictReader(f))
pilot=read('reference/scores.csv')
metrics=read('results/metrics.csv')
preds=read('results/predictions.csv')
audit=read('results/audio_audit.csv')
split=read('results/split.csv')
current={(r['seed'],r['method'],r['file']):r for r in preds if r['plan']=='original' and r['valve']=='00' and r['model']=='AE'}
pairs=[(r,current[r['seed'],'top7' if r['method']=='top10' else 'mean',r['file']]) for r in pilot]
assert len(pairs)==1314 and all(a['label']==b['label'] and a['alert']==b['alert'] for a,b in pairs)
maxerr=max(abs(float(a['score'])-float(b['score'])) for a,b in pairs)
assert maxerr<1e-5
assert len({r['pcm_sha256'] for r in audit})==len(audit)==1679
assert len(metrics)==50
fields=('valve','plan','model','seed','method')
key=lambda r:tuple(r[f] for f in fields)
grouped={}
for r in preds:
    grouped.setdefault(key(r),[]).append(r)
for r in metrics:
    part=grouped[key(r)]
    y=np.array([int(p['label']) for p in part])
    s=np.array([float(p['score']) for p in part])
    a=np.array([int(p['alert']) for p in part])
    assert np.array_equal(a,s>float(r['threshold']))
    assert np.allclose([average_precision_score(y,s),roc_auc_score(y,s)],[float(r['ap']),float(r['auc'])])
    assert (int(sum(y*a)),int(sum((1-y)*a)))==(int(r['tp']),int(r['fp']))
seen={(r['valve'],r['plan'],r['file']) for r in split}
assert len(seen)==len(split)
by_path={r['file']:r['sha256'] for r in audit}
original=json.loads((base/'reference/manifest.json').read_text())
assert all(by_path[r['file']]==r['sha256'] for r in original)
assert len(set(by_path.values()))==1679
for r in split:
    assert r['file'] in by_path
    assert r['file'].startswith('valve/test/' if r['role']=='test' else 'valve/train/')
assert len(current)==1314
report=f'Pilot: {len(pairs)} paired scores verified, maximum absolute difference {maxerr:.3g}; decisions match.\nStudy: 50 metric rows recomputed from predictions, 1679 unique decoded clips, distinct file paths and hashes; official split names and original pilot WAV hashes checked.\n'
(base/'results/verification.txt').write_text(report)
print(report,end='')
