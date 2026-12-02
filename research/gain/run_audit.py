"""Recording-gain audit; run with ../v2/.venv/bin/python. Never edits v2 inputs."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import argparse, datetime, hashlib, importlib.util, inspect, json, platform, sys, time, warnings
import joblib
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.io import wavfile
from scipy.signal import stft
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits, threadpool_info

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
IDS = ('00', '02', '04', '06')
GAINS = (-6, 0, 6)
SEEDS = (11, 29, 47)
AE_SETTINGS = dict(hidden_layer_sizes=(96,16,96),max_iter=30,tol=0,n_iter_no_change=30,batch_size=128)
PCA_SETTINGS = dict(n_components=16,svd_solver='full')
threadpool_limits(1)
spec = importlib.util.spec_from_file_location('reference', ROOT/'DEL-Valve-v2/pilot_reference.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str)+'\n')

def blocks(signal):
    _, _, spectrum = stft(signal, fs=16000, nperseg=1024, noverlap=512,
                          boundary=None, padded=False)
    frames = np.log(np.maximum(reference.mel_filters() @ (abs(spectrum)**2), 1e-10)).T
    result = frames[:len(frames)//5*5].reshape(-1, 320)
    assert result.shape == (62, 320) and result.dtype == np.float32
    return result

def prepare_signal(pcm, pipeline, gain_db):
    # All simulated gain and normalization happens in floating point, BEFORE STFT.
    signal = pcm.astype(np.float32)/32768
    signal = signal * np.float32(10**(gain_db/20))
    before_rms = float(np.sqrt(np.mean(signal.astype(np.float64)**2)))
    assert before_rms > 0, 'Silent clip: RMS matching undefined'
    if pipeline == 'rms005':
        signal = signal * np.float32(.05 / before_rms)
    return signal, before_rms

def get_features(records, data, pipeline, gain_db, feature_key, audio_rows):
    partition = 'test' if (records.role=='test').all() else 'train'
    cache = HERE/'cache'/f'{records.valve.iloc[0]}_{partition}_{pipeline}_{gain_db:+d}.npz'
    key = hashlib.sha256((feature_key+records.to_csv(index=False)+pipeline+str(gain_db)).encode()).hexdigest()
    if cache.exists():
        with np.load(cache) as saved:
            if str(saved['key']) == key:
                audio_rows.extend(json.loads(str(saved['audio'])))
                return saved['features']
    xs, stats = [], []
    raw_key = hashlib.sha256((ROOT/'v2/src/pilot_v1.py').read_bytes()+
                            f'{np.__version__}|{scipy.__version__}'.encode()).hexdigest()
    for row in records.itertuples():
        rate, pcm = wavfile.read(data/row.file)
        assert rate == 16000 and pcm.shape == (160000,) and pcm.dtype == np.int16
        signal, source_rms = prepare_signal(pcm, pipeline, gain_db)
        # Reuse the existing content-addressed raw-feature cache at original gain.
        existing = ROOT/'v2/cache'/f'{hashlib.sha256((raw_key+row.sha256).encode()).hexdigest()}.npy'
        reused = pipeline == 'raw' and gain_db == 0 and existing.exists()
        x = np.load(existing) if reused else blocks(signal)
        assert x.shape == (62, 320) and np.isfinite(x).all()
        xs.append(x)
        stats.append(dict(valve=row.valve, file=row.file, role=row.role, label=row.label,
                          pipeline=pipeline, gain_db=gain_db, input_rms=source_rms,
                          output_rms=float(np.sqrt(np.mean(signal.astype(np.float64)**2))),
                          output_peak=float(abs(signal).max()),
                          samples_beyond_unit=int((abs(signal)>1).sum()),
                          existing_raw_feature_cache=bool(reused)))
    xs = np.stack(xs)
    np.savez_compressed(cache, key=key, features=xs, audio=json.dumps(stats))
    audio_rows.extend(stats)
    return xs

def reduce_errors(errors, method):
    return errors.mean(1) if method == 'mean' else np.partition(errors, -7, axis=1)[:, -7:].mean(1)

def errors(model, z):
    flat = z.reshape(-1, 320)
    reconstruction = model.inverse_transform(model.transform(flat)) if isinstance(model, PCA) else model.predict(flat)
    return ((reconstruction-flat)**2).mean(1).reshape(len(z), 62)

def compare_sources(metrics, predictions):
    new = metrics[(metrics.pipeline=='raw') & (metrics.gain_db==0)]
    ref = pd.read_csv(ROOT/'DEL-Valve-v2/results/metrics.csv', dtype={'valve':str, 'seed':str})
    ref = ref[ref.plan=='original'].copy()
    ref['seed'] = ref.seed.fillna('0').replace('n/a', '0').astype(int)
    ref['model'] = ref.model.str.lower()
    native = pd.read_csv(ROOT/'v2/results/all_metrics.csv', dtype={'id':str})
    native = native[(native.variant=='core') & (native.rule=='pilot08') & native.method.isin(['mean','top7'])].rename(columns={'id':'valve'})
    rows = []
    for name, old in [('DEL-Valve-v2 (Linux saved)', ref), ('v2 (Mac saved)', native)]:
        joined = new.merge(old, on=['valve','model','seed','method'], suffixes=('_new','_reference'), validate='one_to_one')
        assert len(joined) == 32
        for r in joined.to_dict('records'):
            for metric in ['ap','auc','threshold','fpr','recall','tp','fp','tn','fn']:
                a,b = r[metric+'_new'], r[metric+'_reference']
                rows.append(dict(source=name,valve=r['valve'],model=r['model'],seed=r['seed'],method=r['method'],
                                 metric=metric, observed=a,reference=b,delta=a-b))
    pd.DataFrame(rows).to_csv(HERE/'v2_reproduction.csv', index=False)
    # Match individual test filenames, never row positions across different test orderings.
    oldp = pd.read_csv(ROOT/'DEL-Valve-v2/results/predictions.csv', dtype={'valve':str,'seed':str})
    oldp = oldp[oldp.plan=='original'].copy()
    oldp['seed'] = oldp.seed.fillna('0').replace('n/a','0').astype(int)
    oldp['model'] = oldp.model.str.lower()
    newp = predictions[(predictions.pipeline=='raw') & (predictions.gain_db==0)].copy()
    newp['file'] = newp.file.map(lambda f: Path(f).name)
    joined = newp.merge(oldp, on=['valve','model','seed','method','file','label'], suffixes=('_new','_reference'), validate='one_to_one')
    assert len(joined) == 7032
    joined['score_delta'] = joined.score_new-joined.score_reference
    joined['decision_changed'] = joined.alert_new != joined.alert_reference
    joined.to_csv(HERE/'v2_prediction_comparison.csv', index=False)

def main(data):
    for folder in ['cache','models','errors']:
        (HERE/folder).mkdir(parents=True, exist_ok=True)
    sources = ['README.md','DEL-Valve-v2/README.md','DEL-Valve-v2/PROTOCOL.md',
               'DEL-Valve-v2/run_study.py','DEL-Valve-v2/pilot_reference.py',
               'DEL-Valve-v2/fetch_audio.py','DEL-Valve-v2/results/metrics.csv',
               'DEL-Valve-v2/results/split.csv','DEL-Valve-v2/results/audio_audit.csv',
               'v2/src/experiment.py','v2/src/pilot_v1.py','v2/results/all_metrics.csv',
               'v2/results/audio_audit.csv','results/manifest.json']
    source_hashes = {f:sha(ROOT/f) for f in sources}
    splits = pd.read_csv(ROOT/'DEL-Valve-v2/results/split.csv', dtype={'valve':str})
    splits = splits[splits.plan=='original'].drop(columns='plan').copy()
    assert len(splits)==1679 and splits.file.is_unique
    manifest = pd.read_csv(ROOT/'DEL-Valve-v2/results/audio_audit.csv', dtype={'valve':str})
    splits = splits.merge(manifest[['file','sha256','pcm_sha256']], on='file', validate='one_to_one')
    splits['label'] = splits.file.str.contains('/anomaly_').astype(int)
    assert splits.sha256.is_unique and splits.pcm_sha256.is_unique
    missing = [f for f in splits.file if not (data/f).exists()]
    if missing:
        raise FileNotFoundError('Missing audio; use existing DEL-Valve-v2/fetch_audio.py then pass --data. First: '+missing[0])
    for row in splits.itertuples():
        assert sha(data/row.file)==row.sha256, row.file
    # Check both saved manifests and all four v2 core partitions.
    manifest_v1=json.loads((ROOT/'results/manifest.json').read_text())
    hashes=splits.set_index('file').sha256.to_dict()
    assert all(hashes[r['file']]==r['sha256'] for r in manifest_v1)
    for valve in IDS:
        s=splits[splits.valve==valve]
        native=pd.read_csv(ROOT/f'v2/results/split_core_{valve}.csv',dtype={'id':str})
        assert set(zip(s.file,s.role,s.sha256))==set(zip(native.file,native.role,native.sha256))
        assert s.groupby('role').size().to_dict()=={'calibration':50,'fit':150,'test':219 if valve=='00' else 220}
    splits.to_csv(HERE/'wav_manifest.csv', index=False)
    feature_key=hashlib.sha256((inspect.getsource(blocks)+inspect.getsource(prepare_signal)+
                  sha(ROOT/'DEL-Valve-v2/pilot_reference.py')+np.__version__+scipy.__version__).encode()).hexdigest()
    env=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,
             sklearn=sklearn.__version__,threads=threadpool_info(),data=str(data.resolve()),
             source_hashes=source_hashes,script_sha256=sha(__file__),utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save_json(HERE/'environment.json',env)
    metrics,predictions,calibrations,audio_rows,receipts=[],[],[],[],[]
    for valve in IDS:
        s=splits[splits.valve==valve]
        train=s[s.role!='test'].sort_values('file').reset_index(drop=True)
        test=s[s.role=='test'].copy().reset_index(drop=True)
        # Saved reference orders test normal, then anomaly.
        test=test.sort_values(['label','file']).reset_index(drop=True)
        cal=(train.role=='calibration').to_numpy()
        y=test.label.to_numpy()
        for pipeline in ['raw','rms005']:
            started=time.perf_counter()
            train_x=get_features(train,data,pipeline,0,feature_key,audio_rows)
            test_x={g:get_features(test,data,pipeline,g,feature_key,audio_rows) for g in GAINS}
            scaler=StandardScaler().fit(train_x[~cal].reshape(-1,320))
            z=scaler.transform(train_x.reshape(-1,320)).reshape(train_x.shape)
            fit_x=z[~cal].reshape(-1,320)
            tz={g:scaler.transform(x.reshape(-1,320)).reshape(x.shape) for g,x in test_x.items()}
            for kind,seed in [('ae',seed) for seed in SEEDS]+[('pca',0)]:
                name=f'{valve}_{pipeline}_{kind}_{seed}'
                key=hashlib.sha256((feature_key+sklearn.__version__+s.to_csv(index=False)+name+
                     json.dumps(AE_SETTINGS if kind=='ae' else PCA_SETTINGS,sort_keys=True)+
                     inspect.getsource(StandardScaler.transform)+inspect.getsource(StandardScaler.fit)).encode()).hexdigest()
                modelpath=HERE/'models'/f'{name}.joblib'
                receiptpath=HERE/'models'/f'{name}.json'
                if receiptpath.exists() and modelpath.exists() and json.loads(receiptpath.read_text())['key']==key:
                    saved=joblib.load(modelpath)
                    model=saved['model'];receipt=json.loads(receiptpath.read_text())
                    assert np.array_equal(saved['scaler'].mean_,scaler.mean_)
                else:
                    model=MLPRegressor(**AE_SETTINGS,random_state=seed) if kind=='ae' else PCA(**PCA_SETTINGS)
                    t=time.perf_counter()
                    with warnings.catch_warnings(record=True) as ws:
                        warnings.simplefilter('always')
                        model.fit(fit_x,fit_x) if kind=='ae' else model.fit(fit_x)
                    receipt=dict(key=key,valve=valve,pipeline=pipeline,model=kind,seed=seed,
                                 fit_seconds=time.perf_counter()-t,epochs=getattr(model,'n_iter_',None),
                                 loss_curve=getattr(model,'loss_curve_',None),warnings=[str(w.message) for w in ws],
                                 fit_files=train[~cal].file.tolist(),calibration_files=train[cal].file.tolist(),
                                 dtype=str(fit_x.dtype),parameters=model.get_params())
                    joblib.dump(dict(model=model,scaler=scaler,key=key),modelpath)
                    save_json(receiptpath,receipt)
                receipts.append(receipt)
                ce=errors(model,z[cal]);te={g:errors(model,x) for g,x in tz.items()}
                np.savez_compressed(HERE/'errors'/f'{name}.npz',cal=ce,**{f'test_{g:+d}':e for g,e in te.items()},
                                    cal_files=train[cal].file.to_numpy(dtype=str),files=test.file.to_numpy(dtype=str),labels=y)
                for method in ['mean','top7']:
                    c=reduce_errors(ce,method);threshold=float(np.sort(c)[-5])
                    common=dict(valve=valve,pipeline=pipeline,model=kind,seed=seed,method=method,threshold=threshold)
                    calibrations.extend(dict(**common,file=f,score=float(value),alert=int(value>threshold)) for f,value in zip(train[cal].file,c))
                    for g,e in te.items():
                        scores=reduce_errors(e,method);alert=scores>threshold
                        tp=int(alert[y==1].sum());fp=int(alert[y==0].sum())
                        n=int((y==0).sum());a=int((y==1).sum())
                        metrics.append(dict(**common,gain_db=g,fit_n=150,cal_n=50,cal_alerts=int((c>threshold).sum()),
                                            test_n=len(y),normal_n=n,anomaly_n=a,tp=tp,fp=fp,tn=n-fp,fn=a-tp,
                                            fpr=fp/n,recall=tp/a,ap=average_precision_score(y,scores),auc=roc_auc_score(y,scores)))
                        predictions.extend(dict(**common,gain_db=g,file=f,label=int(label),score=float(value),alert=int(flag))
                                           for f,label,value,flag in zip(test.file,y,scores,alert))
                print('completed',name,flush=True)
            print(valve,pipeline,'seconds',round(time.perf_counter()-started,2),flush=True)
    m=pd.DataFrame(metrics);p=pd.DataFrame(predictions)
    m.to_csv(HERE/'metrics.csv',index=False);p.to_csv(HERE/'predictions.csv',index=False)
    pd.DataFrame(calibrations).to_csv(HERE/'calibration_scores.csv',index=False)
    pd.DataFrame(audio_rows).to_csv(HERE/'amplitude_audit.csv',index=False)
    # Seeds first, then equal valve weighting. AP is never computed on pooled scores.
    per=m.groupby(['valve','pipeline','model','method','gain_db'],as_index=False)[['ap','auc','fpr','recall','fp','tp','normal_n','anomaly_n']].mean()
    per.to_csv(HERE/'per_valve.csv',index=False)
    macro=per.groupby(['pipeline','model','method','gain_db'],as_index=False)[['ap','auc','fpr','recall']].mean()
    macro.to_csv(HERE/'macro.csv',index=False)
    compare_sources(m,p)
    checks=[]
    for pipeline,method,expected in [('raw','mean',.589),('raw','top7',.700),('rms005','mean',.596),('rms005','top7',.707)]:
        observed=float(macro[(macro.pipeline==pipeline)&(macro.model=='ae')&(macro.method==method)&(macro.gain_db==0)].ap.iloc[0])
        checks.append(dict(metric='ap',pipeline=pipeline,method=method,gain_db=0,expected=expected,observed=observed,delta=observed-expected,
                           tolerance=.0015,within_tolerance=abs(observed-expected)<=.0015,rounding_match=f'{observed:.3f}'==f'{expected:.3f}'))
    for gain,expected in [(-6,.363),(0,.116),(6,.445)]:
        observed=float(macro[(macro.pipeline=='raw')&(macro.model=='ae')&(macro.method=='top7')&(macro.gain_db==gain)].fpr.iloc[0])
        checks.append(dict(metric='fpr',pipeline='raw',method='top7',gain_db=gain,expected=expected,observed=observed,delta=observed-expected,
                           tolerance=.0015,within_tolerance=abs(observed-expected)<=.0015,rounding_match=f'{100*observed:.1f}'==f'{100*expected:.1f}'))
    pd.DataFrame(checks).to_csv(HERE/'previous_audit_checks.csv',index=False)
    assert source_hashes=={f:sha(ROOT/f) for f in sources},'Source evidence changed'
    save_json(HERE/'run_summary.json',dict(models=len(receipts),metrics=len(m),predictions=len(p),wav_files=len(splits),
              original_evidence_unchanged=True,feature_key=feature_key,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print(macro.to_string(index=False),flush=True)
    print(pd.DataFrame(checks).to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'v2/data')
    main(parser.parse_args().data)
