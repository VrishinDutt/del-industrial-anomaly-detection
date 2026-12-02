from pathlib import Path
import requests,json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
sources={'zenodo':'https://zenodo.org/records/3678171','dcase_task':'https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds','mimii_paper':'https://arxiv.org/pdf/1909.09347','dcase_paper':'https://arxiv.org/pdf/2006.05822','mimii_html':'https://arxiv.org/html/1909.09347','dcase_html':'https://arxiv.org/html/2006.05822'}
meta=[]
for name,url in sources.items():
 r=requests.get(url,timeout=60);r.raise_for_status();p=R/'sources'/(name+('.pdf' if '_paper' in name else '.html'));p.write_bytes(r.content)
 meta.append(dict(name=name,url=url,path=str(p.relative_to(R)),sha256=hashlib.sha256(r.content).hexdigest(),retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status=r.status_code))
(R/'sources/source_manifest.json').write_text(json.dumps(meta,indent=2))
