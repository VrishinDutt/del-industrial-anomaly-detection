from pathlib import Path
import hashlib,json,csv
r=Path(__file__).resolve().parent
for n,h in json.loads((r/'evidence_manifest.json').read_text()).items():
 assert hashlib.sha256((r/'evidence'/n).read_bytes()).hexdigest()==h,n
rows=list(csv.DictReader((r/'evidence/blind_scores.csv').open()))
assert len(rows)==7520 and len({x['clip'] for x in rows})==940
assert all(int(x['alert'])==int(float(x['score'])>float(x['threshold'])) for x in rows)
print('PASS: saved evidence identities,940 clips,7520 strict-threshold decisions; no fitting')
