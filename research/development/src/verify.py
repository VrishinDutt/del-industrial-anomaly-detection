"""Independent checkpoint invariants and CSV/plot source reconciliation, no refitting."""
from pathlib import Path
import json,hashlib,sys,time,collections
import numpy as np,pandas as pd,nbformat
from sklearn.metrics import average_precision_score,roc_auc_score
from bs4 import BeautifulSoup
R=Path(__file__).resolve().parents[1];O=R/'results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checks={};t=time.perf_counter()
# Preserve v1 including ignored/user files recorded at entry.
old=json.loads((R/'evidence/v1_hashes.json').read_text())
assert all(sha(R.parent/p)==v for p,v in old.items());checks['v1_hashes_unchanged']=len(old)
assert sha(R/'src/pilot_v1.py')==sha(R.parent/'run_pilot.py');checks['pilot_source_identical']=True
archive=json.loads((R/'evidence/download_verified.json').read_text());assert archive['actual_md5']==archive['published_md5'] and archive['all_entry_CRC_verified'];checks['full_archive_md5_and_CRC']=True
audit=pd.read_csv(O/'audio_audit.csv',dtype={'id':str});assert audit.file.is_unique and audit.sha256.is_unique and audit.pcm_sha256.is_unique
assert (audit.sample_rate==16000).all() and (audit.samples==160000).all() and (audit.channels==1).all() and (audit.pcm_bits==16).all()
assert set(audit.id)=={'00','02','04','06'};checks['decoded_wavs']=len(audit)
counts=pd.read_csv(O/'data_counts.csv',dtype={'id':str});assert counts.distinct_files.sum()==len(audit)
assert not json.loads((R/'evidence/duplicate_checks.json').read_text())['near_duplicate_pairs']
for split in O.glob('split_*.csv'):
 s=pd.read_csv(split,dtype={'id':str});assert s.file.is_unique and s.sha256.is_unique
 assert not s[s.role!='test'].label.any()
 assert s[s.role=='test'].file.str.contains('/test/').all()
 assert s[s.role!='test'].file.str.contains('/train/').all()
 match=s.merge(audit[['file','sha256','pcm_sha256']],on='file',suffixes=('_manifest','_audit'),validate='one_to_one')
 assert len(match)==len(s) and (match.sha256_manifest==match.sha256_audit).all() and match.pcm_sha256.is_unique
checks['manifests_checked']=len(list(O.glob('split_*.csv')))
m=pd.read_csv(O/'all_metrics.csv',dtype={'id':str});p=pd.read_csv(O/'all_predictions.csv',dtype={'id':str});keys=['variant','id','model','seed','method','rule']
assert not m.duplicated(keys).any();assert not p.duplicated(keys+['file']).any();groups=p.groupby(keys);n=0
for r in m.itertuples():
 key=tuple(getattr(r,k) for k in keys);g=groups.get_group(key);y=g.label.to_numpy();a=g.score.to_numpy()>r.threshold
 assert len(g)==r.test_n and np.array_equal(a,g.alert.astype(bool))
 assert (g.threshold==r.threshold).all()
 tp=int((a&(y==1)).sum());fp=int((a&(y==0)).sum());tn=int((~a&(y==0)).sum());fn=int((~a&(y==1)).sum())
 assert (tp,fp,tn,fn)==(r.tp,r.fp,r.tn,r.fn)
 for actual,expected in [(tp/(tp+fn),r.recall),(fp/(fp+tn),r.fpr),(tp/(tp+fp) if tp+fp else 0.,r.precision),(average_precision_score(y,g.score),r.ap),(roc_auc_score(y,g.score),r.auc),(y.mean(),r.prevalence)]:assert np.isclose(actual,expected,atol=1e-12)
 err=np.load(O/f'{r.variant}_{r.id}_{r.model}_{r.seed}_errors.npz');k=int(r.k);cal=np.partition(err['cal'],-k,axis=1)[:,-k:].mean(1);s=np.partition(err['test'],-k,axis=1)[:,-k:].mean(1)
 idx=min(len(cal)-1,int(np.ceil(.95*(len(cal)+1)))-1) if r.rule=='primary05' else len(cal)-5
 assert np.isclose(np.sort(cal)[idx],r.threshold,atol=1e-12)
 assert int((cal>r.threshold).sum())==r.cal_alerts
 expected=pd.DataFrame({'file':err['files'],'expected':s});comp=g.merge(expected,on='file',validate='one_to_one');np.testing.assert_allclose(comp.score,comp.expected,rtol=1e-12,atol=1e-12)
 n+=1
checks['metric_rows_recomputed']=n;checks['per_clip_prediction_rows']=len(p)
# Display tables and plots read from the same per-ID/seed rows; verify stored reductions.
core=m[(m.variant=='core')&(m.rule=='primary05')&m.method.isin(['mean','top7'])]
macro=pd.read_csv(O/'macro_core.csv').sort_values(['model','method']).reset_index(drop=True)
expected=core.groupby(['model','method'])[['recall','fpr','ap','auc']].mean().reset_index().sort_values(['model','method']).reset_index(drop=True)
pd.testing.assert_frame_equal(macro,expected,check_exact=False,atol=1e-12)
means=pd.read_csv(O/'core_id_seedmeans.csv',dtype={'id':str}).sort_values(['id','method']).reset_index(drop=True)
e=core[core.model=='ae'].groupby(['id','method'])[['recall','fpr','ap','auc']].mean().reset_index();pd.testing.assert_frame_equal(means,e,check_exact=False,atol=1e-12)
checks['summary_reductions_match_plot_inputs']=True
examples=json.loads((O/'examples.json').read_text());categories=[]
for e in examples:
 g=p[(p.variant=='core')&(p.id==e['id'])&(p.model=='ae')&(p.seed==11)&(p.rule=='primary05')&(p.file==e['file'])]
 for method,v in e['values'].items():
  r=g[g.method==method].iloc[0];assert r.alert==v['alert'] and np.isclose(r.score,v['score']) and np.isclose(r.threshold,v['threshold'])
 assert sha(R/e['audio'])==sha(R/'data'/e['file'])
 np.testing.assert_array_equal(sorted(np.argsort(e['errors'])[-7:]),sorted(e['top7_indices']))
 assert (R/e['figure']).exists();categories.append(e['category'])
assert 'Both missed (actual anomaly)' in categories and 'False alert on normal' in categories
checks['real_examples_verified']=len(examples)
# Notebook clean-kernel outputs populated and free of error records.
nb=nbformat.read(R/'walkthrough.ipynb',as_version=4);codes=[c for c in nb.cells if c.cell_type=='code'];assert all(c.execution_count is not None for c in codes)
assert not [o for c in codes for o in c.outputs if o.output_type=='error'];receipt=json.loads((R/'evidence/notebook_execution.json').read_text());assert receipt['clean_kernel'] and not receipt['errors'];checks['executed_notebook_cells']=len(codes)
# Local links and images; external HTTP/data links are not rewritten or assumed available.
receiptpath=R/'evidence/verification.json';receiptpath.write_text('{}\n')
links=0
for file in R.glob('*.html'):
 soup=BeautifulSoup(file.read_text(),'html.parser')
 for tag in soup.find_all(['a','img','audio','script','link']):
  value=tag.get('href') or tag.get('src')
  if not value or value.startswith(('http:','https:','data:','#','blob:','javascript:')):continue
  assert (file.parent/value.split('#')[0]).exists(),(file,value);links+=1
checks['local_HTML_links_resolved']=links
settings=list(O.glob('core_*_ae_*.json'))+list(O.glob('block_*_ae_*.json'))+list(O.glob('budget75_*_ae_*.json'))
assert len(settings)==36;assert all(json.loads(p.read_text())['parameters']==65040 for p in settings)
checks['AE_fits']=len(settings);checks['PCA_fits']=len(list(O.glob('*_*_pca_0.json')))
checks['full_retraining_receipt']=json.loads((R/'evidence/pilot_retraining_comparison.json').read_text())
checks['colab_runtime_verified']=False;checks['institutional_requirements_verified']=False;checks['source_session_independence_established']=False
checks['seconds']=time.perf_counter()-t;checks['status']='PASS for local technical checks; open scientific/institutional items retained'
receiptpath.write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks,indent=2))
