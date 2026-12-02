"""Recompute the frozen benchmark from official labels, without fitting a model."""
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

root = Path(__file__).resolve().parent
result = root / 'results'

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def audit(label_file):
    lock = json.loads((result/'before_labels.json').read_text())
    for field,path in [('protocol',root/'PROTOCOL.md'), ('blind_scores.csv',result/'blind_scores.csv'),
                       ('manifest.csv',result/'manifest.csv')]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == lock[field], field
    raw = label_file.read_bytes()
    assert hashlib.md5(raw).hexdigest() == 'f16aaa185df9906e588864aaf7cb58ea'
    valve_section = False
    labels = {}
    for row in csv.reader(io.StringIO(raw.decode('utf-8-sig'))):
        if not row:
            continue
        name = row[0].strip()
        if not name.endswith('.wav'):
            valve_section = name.lower() == 'valve'
        elif valve_section:
            assert name not in labels and row[2].strip() in ('0','1')
            labels[name] = int(row[2].strip())
    blind = read(result/'blind_scores.csv')
    manifest = read(result/'manifest.csv')
    assert len(labels) == 940 and len(blind) == 7520 and len(manifest) == 1540
    assert Counter((r['valve'],r['role']) for r in manifest) == {
        (v,role): count for v, n in [('01',220),('03',220),('05',500)]
        for role, count in [('fit',150),('calibration',50),('test',n)]}
    assert {Path(r['file']).name for r in manifest if r['role']=='test'} == set(labels)
    dev = read(root/'dev_audio_audit.csv')
    for column in ('sha256','pcm_sha256'):
        values = {r[column] for r in manifest}
        assert len(values) == len(manifest)
        assert not values & {r[column] for r in dev}
    items = defaultdict(dict)
    key = lambda r: (r['valve'],r['model'],r['seed'],r['rule'])
    for r in blind:
        group = items[key(r)]
        assert r['clip'] not in group
        group[r['clip']] = r
    metrics = read(result/'metrics.csv')
    assert len(metrics) == len(items) == 24 and {key(r) for r in metrics} == set(items)
    for row in metrics:
        group = items[key(row)]
        assert set(group) == {c for c in labels if c.startswith('id_'+row['valve']+'_')}
        y = np.array([bool(labels[c]) for c in group])
        score = np.array([float(r['score']) for r in group.values()])
        thresholds = {float(r['threshold']) for r in group.values()}
        assert len(thresholds)==1 and np.isfinite(score).all() and np.isfinite(next(iter(thresholds)))
        alerts = score > next(iter(thresholds))
        assert np.array_equal(alerts,[bool(int(r['alert'])) for r in group.values()])
        fpr, tpr, _ = roc_curve(y,score,drop_intermediate=False)
        known = dict(normal=sum(~y),anomaly=sum(y),tp=sum(alerts & y),fp=sum(alerts & ~y),
                     ap=average_precision_score(y,score),auc=roc_auc_score(y,score),
                     recall=alerts[y].mean(),fpr=alerts[~y].mean(),recall_at_5pct=max(tpr[fpr<=.05]))
        assert all(np.isclose(value,float(row[k]),rtol=0,atol=1e-12) for k,value in known.items()),key(row)
    per_valve={}
    for v in ('01','03','05'):
        subset = [r for r in metrics if r['valve']==v and r['model']=='AE']
        per_valve[v] = {k: mean(float(r[k]) for r in subset if r['rule']=='top7') -
                           mean(float(r[k]) for r in subset if r['rule']=='mean')
                        for k in ('ap','recall','fpr','recall_at_5pct')}
    other={k: mean(per_valve[v][k] for v in ('03','05')) for k in per_valve['01']}
    return dict(metric_rows=len(metrics),score_rows=len(blind),test_clips=len(labels),
                manifest_rows=len(manifest),thresholds='strictly greater than saved threshold',
                protocol_and_evidence_hashes_match=True,official_label_md5=hashlib.md5(raw).hexdigest(),
                deltas_by_valve=per_valve, sensitivity_excluding_01=other)

if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
