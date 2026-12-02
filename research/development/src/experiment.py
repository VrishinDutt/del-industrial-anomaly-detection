"""DEL v2: immutable plan, normal-only fitting/calibration, resumable paired experiments."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,hashlib,time,csv,sys,platform,warnings,argparse,datetime,wave,collections
import numpy as np,pandas as pd,joblib,scipy,sklearn,psutil
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve,confusion_matrix
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits,threadpool_info
import pilot_v1 as pilot
threadpool_limits(1)
R=Path(__file__).resolve().parents[1];DATA=R/'data';OUT=R/'results'
IDS=['00','02','04','06'];SEEDS=[11,29,47]
def sha(b):return hashlib.sha256(b).hexdigest()
def savej(p,x):p.write_text(json.dumps(x,indent=2,default=str)+'\n')
def event(kind,**kw):
 with (R/'evidence/exposure.jsonl').open('a') as f:f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),event=kind,**kw))+'\n')
def saved_metrics():
 old=pd.read_csv(R.parent/'results/metrics.csv');scores=pd.read_csv(R.parent/'results/scores.csv');rows=[]
 for _,m in old.iterrows():
  s=scores[(scores.seed==m.seed)&(scores.method==m.method)];y=s.label.to_numpy();a=s.score.to_numpy()>m.threshold
  assert (a==s.alert.to_numpy()).all()
  ap=average_precision_score(y,s.score);auc=roc_auc_score(y,s.score)
  assert abs(ap-m.average_precision)<1e-12 and abs(auc-m.roc_auc)<1e-12
  fp=int(a[y==0].sum());tp=int(a[y==1].sum());assert fp==m.false_positives and tp==m.true_positives
  fpr,tpr,_=roc_curve(y,s.score,drop_intermediate=False)
  rows.append(dict(seed=int(m.seed),method=m.method,ap=ap,auc=auc,tp=tp,fp=fp,tn=int((y==0).sum())-fp,fn=int(y.sum())-tp,retrospective_recall_at_5FP=float(tpr[fpr<=.05+1e-12].max())))
 pd.DataFrame(rows).to_csv(OUT/'v1_saved_recomputed.csv',index=False)
 print('Saved pilot metrics independently recomputed',flush=True)
def audit():
 assert (R/'evidence/download_verified.json').exists(),'Run download.py first'
 event('first_additional_ID_label_inventory_access',scope='archive filenames; labels inferred from official filenames; no prior-history freshness claim')
 rows=[];signatures=[];segments=collections.defaultdict(list);t=time.perf_counter()
 paths=sorted((DATA/'valve').rglob('*.wav'))
 for p in paths:
  rate,x=wavfile.read(p);parts=p.stem.split('_');id=parts[2];label=int(parts[0]=='anomaly');seq=int(parts[3]);rel=str(p.relative_to(DATA))
  with wave.open(str(p)) as w: channels=w.getnchannels();width=w.getsampwidth();compression=w.getcomptype()
  valid=rate==16000 and x.shape==(160000,) and x.dtype==np.int16 and channels==1 and width==2 and compression=='NONE'
  assert valid,p
  f=x.astype(np.float64)/32768;rms=float(np.sqrt(np.mean(f*f)))
  rows.append(dict(file=rel,id=id,official_partition=p.parent.name,label=label,sequence=seq,filename_block_proxy=seq//50,sha256=sha(p.read_bytes()),pcm_sha256=sha(x.tobytes()),sample_rate=rate,channels=channels,samples=len(x),duration=len(x)/rate,pcm_bits=width*8,compression=compression,peak=float(abs(f).max()),rms=rms,dbfs=20*np.log10(max(rms,1e-12)),clipped_samples=int((abs(x.astype(np.int32))>=32767).sum()),zero_samples=int((x==0).sum()),near_silent_fraction=float((abs(x.astype(np.int32))<=1).mean()),zcr=float(np.mean(x[1:].astype(np.int32)*x[:-1].astype(np.int32)<0)),session='unavailable',source_recording='unavailable',noise_group='unavailable',snr_db='unavailable',operating_condition='unavailable'))
  z=x[::160].astype(np.float32);z-=z.mean();z/=max(float(np.linalg.norm(z)),1e-12);signatures.append(z)
  for sec in range(10):
   b=x[sec*16000:(sec+1)*16000]
   if np.std(b)>1:segments[sha(b.tobytes())].append((rel,sec))
 df=pd.DataFrame(rows);df.to_csv(OUT/'audio_audit.csv',index=False)
 df.groupby(['id','official_partition','label']).size().rename('distinct_files').to_csv(OUT/'data_counts.csv')
 duplicate={k:[g.file.tolist() for _,g in df.groupby(k) if len(g)>1] for k in ['sha256','pcm_sha256']}
 shared=[v for v in segments.values() if len({x[0] for x in v})>1]
 # Plausible near duplicates: aligned coarse waveform cosine candidates, confirmed on full PCM.
 sig=np.stack(signatures);dist,ind=NearestNeighbors(n_neighbors=2,metric='cosine',algorithm='brute').fit(sig).kneighbors(sig)
 pairs=[];seen=set()
 for i in range(len(paths)):
  j=int(ind[i,1]);key=tuple(sorted((i,j)))
  if key in seen or dist[i,1]>.02:continue
  seen.add(key);_,a=wavfile.read(paths[i]);_,b=wavfile.read(paths[j]);corr=float(np.corrcoef(a,b)[0,1])
  if abs(corr)>=.995:pairs.append(dict(a=str(paths[i].relative_to(DATA)),b=str(paths[j].relative_to(DATA)),correlation=corr))
 savej(R/'evidence/duplicate_checks.json',dict(exact_groups=duplicate,shared_exact_1s_segments=shared,near_duplicate_pairs=pairs,method='SHA256 WAV and decoded PCM; exact nonconstant 1s aligned segments; nearest coarse aligned waveform candidate cosine>=.98 confirmed full PCM abs correlation>=.995. Does not rule out shifted, differently mixed, or adjacent source reuse.',max_coarse_similarity=float(1-dist[:,1].min())))
 assert not any(duplicate.values()),'Detected exact duplicates require group-aware split resolution'
 assert not shared and not pairs,'Detected possible dependence requires review before fitting'
 unexpected=[str(p.relative_to(DATA)) for p in (DATA/'valve').rglob('*') if p.is_file() and p.suffix!='.wav']
 savej(R/'evidence/audit_summary.json',dict(n_files=len(df),decode_failures=0,invalid_format=0,exclusions=0,unexpected_files=unexpected,total_clipped_samples=int(df.clipped_samples.sum()),files_with_clipping=int((df.clipped_samples>0).sum()),silent_files=int((df.rms==0).sum()),near_silent_files=int((df.near_silent_fraction>.99).sum()),audit_seconds=time.perf_counter()-t,session_metadata_available=False,notes='All official files audited, including unused training files. No genuine sessions, SNR or source matching recovered. Disjoint hashes do not establish independence.'))
 print('Audio audited',len(df),'files',flush=True)
def features(files):
 config=sha((R/'src/pilot_v1.py').read_bytes()+f'{np.__version__}|{scipy.__version__}'.encode());xs=[];t=time.perf_counter();nnew=0
 for file in files:
  p=DATA/file;key=sha((config+sha(p.read_bytes())).encode());cache=R/'cache'/f'{key}.npy'
  if cache.exists():x=np.load(cache)
  else:
   x=pilot.load_clips([p])[0];assert x.shape==(62,320);np.save(cache,x);nnew+=1
  xs.append(x)
 return np.stack(xs),dict(seconds=time.perf_counter()-t,new_clips=nnew,total_clips=len(files),feature_config_key=config)
def split(id,variant):
 train=sorted(str(p.relative_to(DATA)) for p in (DATA/'valve/train').glob(f'normal_id_{id}_*.wav'))[:200]
 assert len(train)==200
 fit=[p for i,p in enumerate(train) if i%4!=0];cal=[p for i,p in enumerate(train) if i%4==0]
 if variant=='block':fit,cal=train[:150],train[150:]
 if variant=='budget75':fit=fit[:75]
 test=sorted(str(p.relative_to(DATA)) for p in (DATA/'valve/test').glob(f'*_id_{id}_*.wav'))
 rec=[dict(file=p,role=role,id=id,label=int('/anomaly_' in p),sha256=sha((DATA/p).read_bytes()),variant=variant) for role,fs in [('fit',fit),('calibration',cal),('test',test)] for p in fs]
 df=pd.DataFrame(rec);assert df.file.is_unique and df.sha256.is_unique;assert (df[df.role!='test'].label==0).all()
 df.to_csv(OUT/f'split_{variant}_{id}.csv',index=False)
 return fit,cal,test,np.array([int('/anomaly_' in p) for p in test])
def error(model,scaler,x):
 z=scaler.transform(x.reshape(-1,320));t=time.perf_counter()
 pred=model.inverse_transform(model.transform(z)) if isinstance(model,PCA) else model.predict(z)
 return ((pred-z)**2).mean(1).reshape(len(x),62),time.perf_counter()-t

def measures(y,s,threshold):
 a=s>threshold;tn,fp,fn,tp=confusion_matrix(y,a,labels=[0,1]).ravel();fpr,tpr,_=roc_curve(y,s,drop_intermediate=False)
 return dict(tp=int(tp),fp=int(fp),tn=int(tn),fn=int(fn),recall=float(tp/(tp+fn)),precision=float(tp/(tp+fp)) if tp+fp else 0.,fpr=float(fp/(fp+tn)),ap=float(average_precision_score(y,s)),auc=float(roc_auc_score(y,s)),pauc05_standardized=float(roc_auc_score(y,s,max_fpr=.05)),prevalence=float(y.mean()),retrospective_recall_5FPR=float(tpr[fpr<=.05+1e-12].max()))
def experiments(variants=('core','block','budget75')):
 for variant in variants:
  for id in IDS:
   fit,cal,test,y=split(id,variant);runkey=sha((R/'evidence/EXPERIMENT_PLAN.md').read_bytes()+(OUT/f'split_{variant}_{id}.csv').read_bytes()+(R/'src/pilot_v1.py').read_bytes()+Path(__file__).read_bytes())
   fx,ftime=features(fit);cx,ctime=features(cal);tx,ttime=features(test)
   scaler=StandardScaler().fit(fx.reshape(-1,320));z=scaler.transform(fx.reshape(-1,320))
   jobs=[('ae',seed) for seed in SEEDS]+[('pca',0)]
   for kind,seed in jobs:
    name=f'{variant}_{id}_{kind}_{seed}';done=OUT/f'{name}.json'
    if done.exists() and json.loads(done.read_text())['runkey']==runkey:print('resume',name,flush=True);continue
    model=MLPRegressor(hidden_layer_sizes=(96,16,96),activation='relu',solver='adam',batch_size=128,learning_rate_init=.001,max_iter=30,tol=0,n_iter_no_change=30,random_state=seed) if kind=='ae' else PCA(n_components=16,svd_solver='full')
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as ww:
     warnings.simplefilter('always');model.fit(z,z) if kind=='ae' else model.fit(z)
    elapsed=time.perf_counter()-t;ce,cs=error(model,scaler,cx);te,ts=error(model,scaler,tx)
    joblib.dump(dict(model=model,scaler=scaler,runkey=runkey,fit_files=fit,cal_files=cal),R/'models'/f'{name}.joblib')
    np.savez_compressed(OUT/f'{name}_errors.npz',cal=ce,test=te,files=np.array(test),cal_files=np.array(cal),labels=y)
    event('held_out_results_computed',id=id,variant=variant,model=kind,seed=seed)
    rows=[];preds=[];fractions=[.05,.10,.20,1.] if variant=='core' else [.10,1.]
    for frac in fractions:
     k=int(np.ceil(62*frac));method='mean' if k==62 else f'top{k}'
     a=np.partition(ce,-k,axis=1)[:,-k:].mean(1);s=np.partition(te,-k,axis=1)[:,-k:].mean(1)
     for rule in ['primary05','pilot08']:
      idx=min(len(a)-1,int(np.ceil(.95*(len(a)+1)))-1) if rule=='primary05' else len(a)-5
      threshold=float(np.sort(a)[idx]);m=measures(y,s,threshold)
      rows.append(dict(variant=variant,id=id,model=kind,seed=seed,method=method,rule=rule,fit_n=len(fit),cal_n=len(cal),test_n=len(test),cal_alerts=int((a>threshold).sum()),threshold=threshold,k=k,**m))
      preds.extend(dict(variant=variant,id=id,model=kind,seed=seed,method=method,rule=rule,file=p,label=int(label),score=float(value),threshold=threshold,alert=int(value>threshold)) for p,label,value in zip(test,y,s))
    pd.DataFrame(rows).to_csv(OUT/f'{name}_metrics.csv',index=False);pd.DataFrame(preds).to_csv(OUT/f'{name}_predictions.csv',index=False)
    savej(done,dict(runkey=runkey,training_seconds=elapsed,inference_cal_seconds=cs,inference_test_seconds=ts,feature_fit=ftime,feature_cal=ctime,feature_test=ttime,rss_after_fit_bytes=psutil.Process().memory_info().rss,epochs=getattr(model,'n_iter_',None),loss_curve=getattr(model,'loss_curve_',None),warnings=[str(w.message) for w in ww],parameters=sum(x.size for x in model.coefs_+model.intercepts_) if kind=='ae' else None,precision=str(z.dtype),pca_variance_explained=float(model.explained_variance_ratio_.sum()) if kind=='pca' else None))
    print('finished',name,round(elapsed,3),'seconds',flush=True)
 for suffix in ['metrics','predictions']:
  pd.concat([pd.read_csv(p,dtype={'id':str}) for p in sorted(OUT.glob(f'*_*_*_*_{suffix}.csv'))],ignore_index=True).to_csv(OUT/f'all_{suffix}.csv',index=False)
 # loudness diagnostic, not threshold selection or tuning
 auditdf=pd.read_csv(OUT/'audio_audit.csv',dtype={'id':str});loud=[]
 for id,g in auditdf[auditdf.official_partition=='test'].groupby('id'):
  for col in ['dbfs','zcr','near_silent_fraction','sequence']:
   loud.append(dict(id=id,feature=col,ap=average_precision_score(g.label,g[col]),auc=roc_auc_score(g.label,g[col]),direction='larger score predicts anomaly; direction not tuned'))
 pd.DataFrame(loud).to_csv(OUT/'shortcut_diagnostics.csv',index=False)
def reproduce():
 t=time.perf_counter();pilot.run(DATA,OUT/'pilot_rerun');a=pd.read_csv(OUT/'pilot_rerun/scores.csv');b=pd.read_csv(R.parent/'results/scores.csv')
 m=a.merge(b,on=['seed','method','file','label'],suffixes=('_new','_old'));assert len(m)==len(a)==len(b)
 manifest=json.loads((OUT/'pilot_rerun/manifest.json').read_text());old=json.loads((R.parent/'results/manifest.json').read_text());assert manifest==old
 delta=float(abs(m.score_new-m.score_old).max());same=int((m.alert_new==m.alert_old).sum())
 savej(R/'evidence/pilot_retraining_comparison.json',dict(full_retraining=True,manifest_exact_match=True,rows=len(m),max_abs_score_delta=delta,decisions_equal=same,total_seconds=time.perf_counter()-t,notes='Same pinned scientific package versions; local CPU/Python patch/BLAS may differ from original environment.'))
 print('Pilot full retraining compared; max score deviation',delta,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['saved','audit','reproduce','experiments','all']);a=p.parse_args()
 savej(R/'evidence/environment.json',dict(python=sys.version,platform=platform.platform(),machine=platform.machine(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,threads=threadpool_info(),command=sys.argv,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
 if a.phase in ['saved','all']:saved_metrics()
 if a.phase in ['audit','all']:audit()
 if a.phase in ['reproduce','all']:reproduce()
 if a.phase in ['experiments','all']:experiments()
