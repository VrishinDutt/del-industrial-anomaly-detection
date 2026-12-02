from pathlib import Path
import csv
import base64
import json
from statistics import mean
import html

base=Path(__file__).resolve().parent
with (base/'results/metrics.csv').open() as f:
    data=list(csv.DictReader(f))
measures=[('ap','.3f'),('recall','.1%'),('fpr','.1%'),('recall_at_5pct','.1%')]
def groups(model,valve):
    return [[r for r in data if r['model']==model and r['rule']==rule and (valve=='all' or r['valve']==valve)]
            for rule in ('mean','top7')]
def pairs(gr):
    return [f'{mean(float(r[k]) for r in gr[0]):{fmt}} → {mean(float(r[k]) for r in gr[1]):{fmt}}' for k,fmt in measures]
def table(head,rows):
    def row(items,tag): return '<tr>'+''.join(f'<{tag}>{html.escape(str(v))}</{tag}>' for v in items)+'</tr>'
    return '<div class="scroll"><table><thead>'+row(head,'th')+'</thead><tbody>'+''.join(row(x,'td') for x in rows)+'</tbody></table></div>'
ids=('01','03','05')
ae=groups('AE','all')
apgain=sum(mean(float(r['ap']) for r in b)>mean(float(r['ap']) for r in a) for a,b in [groups('AE',x) for x in ids])
consistent=all(mean(float(r['recall']) for r in b)>mean(float(r['recall']) for r in a) and mean(float(r['fpr']) for r in b)<=mean(float(r['fpr']) for r in a) for a,b in [groups('AE',x) for x in ids])
header=['Valve','Normal / anomaly clips','AP','Frozen recall','Frozen false alarm rate','Recall at 5% cap']
table_ae=[]
for v in ids:
    groups_v=groups('AE',v)
    first=groups_v[0][0]
    table_ae.append([v,f"{first['normal']} / {first['anomaly']}",*pairs(groups_v)])
table_ae.append(['Macro average','940 total',*pairs(ae)])
raw_table=[]
for r in data:
    raw_table.append([r[k] for k in ('valve','model','seed','rule','tp','fp')]+[f"{float(r[k]):.3f}" for k in ('ap','auc')])
reconciliation=json.loads((base/'results/reconciliation.json').read_text())
deltas=reconciliation['deltas_by_valve']
without=reconciliation['sensitivity_excluding_01']
def signed_points(value): return f'{100*value:+.1f} pp'
valve_sensitivity=[
    [v,f"{deltas[v]['ap']:+.3f}",*[signed_points(deltas[v][k]) for k in ('recall','fpr','recall_at_5pct')]]
    for v in ids
]
valve_sensitivity.append(['03 and 05 only',f"{without['ap']:+.3f}",*[signed_points(without[k]) for k in ('recall','fpr','recall_at_5pct')]])
evidence_paths = [base / name for name in (
    'PROTOCOL.md','requirements.txt','fetch_holdout.py','holdout.py','pilot_reference.py',
    'run_gain.py','report.py','audit_holdout.py','dev_audio_audit.csv','results/blind_scores.csv',
    'results/manifest.csv','results/metrics.csv','results/before_labels.json','results/reconciliation.json')]
evidence = ' · '.join(
    f'<a download="{p.name}" data-path="{p.relative_to(base).as_posix()}" href="data:application/octet-stream;base64,{base64.b64encode(p.read_bytes()).decode()}">{p.name}</a>'
    for p in evidence_paths
)
out=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DEL · Held-out valve evaluation</title><style>
body{{background:#f6f4ed;color:#27352b;font:16px/1.55 system-ui,sans-serif;margin:0}}
main{{max-width:920px;margin:auto;padding:35px 20px 58px}}h1,h2{{font-family:Georgia,serif;line-height:1.15}}h1{{font-size:clamp(2rem,6vw,3.5rem);margin:.22em 0}}h2{{margin-top:1.65em}}
.eyebrow{{color:#365e4e;font-weight:700;letter-spacing:.08em;font-size:.8em}}.lead{{padding:16px;background:#e2ebdf;border-left:4px solid #365e4e}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;background:#fffdf8}}td,th{{padding:8px;text-align:left;border-bottom:1px solid #d3dbd2;white-space:nowrap}}th{{background:#dce8db}}a{{color:#295548}}
@media print{{body{{background:white}}main{{padding:0}}table{{font-size:10pt}}h2{{break-after:avoid}}tr{{break-inside:avoid}}.scroll{{overflow:visible}}}}
</style><main><div class="eyebrow">DEEP LEARNING AAT · 30 NOVEMBER 2026</div><h1>How the scoring rule fared on three held-out valves</h1>
<p class="lead">On valves 01, 03 and 05, top-seven improved average precision on <b>{apgain} of 3</b> IDs. The macro AP was <b>{pairs(ae)[0]}</b>. The method <b>{'met' if consistent else 'did not meet'}</b> the preset requirement to improve recall without increasing false alarms on every held-out valve.</p>
<h2>What was fixed in advance</h2><p>Each valve had its own 150 normal training clips and 50 normal calibration clips. We fixed loudness matching, model settings, three neural seeds and both score rules before scoring the official test clips. Predictions and thresholds were saved and hashed before the official labels were fetched. We checked exact audio hashes against the development manifest. The 1,540 used clips passed the check.</p>
<h2>Autoencoder results</h2>{table(header,table_ae)}
<p>Each arrow compares the whole-clip mean with the mean of the seven highest errors. The macro row weights each valve equally and averages three seeds per valve. Frozen decisions use thresholds derived from normal calibration audio. Recall at the 5% cap is a retrospective test sweep. Each clip on valve 05 belongs to the same benchmark valve ID, even though it has more clips.</p>
<h2>Linear PCA comparison</h2>{table(header,[[v,'Same test clips',*pairs(groups('PCA',v))] for v in (*ids,'all')])}
<h2>How much does valve 01 drive the result?</h2>
{table(['Valve','AP change','Frozen recall change','Frozen false alarm change','Recall change at 5% cap'],valve_sensitivity)}
<p>Removing 01 is a post-hoc sensitivity check. The other two valves still gain {without['ap']:+.3f} AP and {signed_points(without['recall'])} frozen recall on average, with {signed_points(without['fpr'])} frozen false alarms. At the retrospective 5% cap, the recall gain drops to {signed_points(without['recall_at_5pct'])}. Keep valve 01 in the primary result.</p>
<h2>Reconciliation</h2>
<p>All 24 metric rows were recomputed from 7,520 saved score rows joined to 940 official labels. The publisher label checksum and the saved hashes for the protocol, scores and manifest matched. The recorded hashes verify byte agreement with the saved lock. The execution sequence is documented by the original run and code. This audit did not retrain the models.</p>
<h2>What this supports</h2><p>This is a repeat study on distinct benchmark valve IDs under asset-specific normal training. Session dependence, microphone placements and performance on actual plant recordings remain unknown. See each valve's frozen recall and false alarm trade-off before choosing a monitoring approach.</p>
<details><summary>Per-seed breakdown</summary>{table(['Valve','Model','Seed','Rule','True positives','False positives','AP','ROC-AUC'],raw_table)}</details>
<details><summary>Reproduce the evaluation and inspect its recorded evidence</summary>
<p>The evidence links mark each file's project-relative path. Keep scripts and the protocol at the project root and keep CSV and JSON results in <code>results/</code>. Earlier HTML downloads flattened these paths. The raw WAVs and official label CSV are fetched separately.</p>
<pre>python fetch_holdout.py audio-cache
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python holdout.py infer audio-cache/data results
python holdout.py evaluate audio-cache/data results</pre>
<p>{evidence}</p></details>
<p>Primary sources: <a href="https://doi.org/10.5281/zenodo.3727685">Normal training</a> · <a href="https://doi.org/10.5281/zenodo.3841772">Evaluation recordings</a> · <a href="https://doi.org/10.5281/zenodo.3951620">Official labels</a>.</p>
</main></html>"""
(base.parent/'DEL_Valve_Heldout_Results.html').write_text(out)
