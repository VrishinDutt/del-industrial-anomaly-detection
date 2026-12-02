"""Run blinded inference and only then join official test labels."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

import numpy as np
import html
from scipy.io import wavfile
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from run_gain import aggregate,features,mel_power,mel_filters,save

BASE=Path(__file__).resolve().parent
LABEL_URL='https://zenodo.org/records/3951620/files/eval_data_list.csv?download=1'
IDS=('01','03','05')
TEST_N={'01':220,'03':220,'05':500}

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def infer(data,out):
    dev=read(BASE/'dev_audio_audit.csv')
    known={r['pcm_sha256'] for r in dev}|{r['sha256'] for r in dev}
    seen=set()
    hashes={}
    rows=[]
    manifest=[]
    bank=mel_filters()
    for valve in IDS:
        train=sorted((data/'valve/train').glob(f'normal_id_{valve}_*.wav'))[:200]
        test=sorted((data/'valve/test').glob(f'id_{valve}_*.wav'))
        assert (len(train),len(test))==(200,TEST_N[valve])
        cal=np.arange(200)%4==0
        for partition,files in [('train',train),('test',test)]:
            for i,file in enumerate(files):
                rel=str(file.relative_to(data))
                wavhash=hashlib.sha256(file.read_bytes()).hexdigest()
                rate,pcm=wavfile.read(file)
                assert (rate,pcm.shape,pcm.dtype)==(16000,(160000,),np.dtype('int16'))
                pcmhash=hashlib.sha256(pcm.astype('<i2',copy=False).tobytes()).hexdigest()
                if wavhash in known or pcmhash in known or pcmhash in seen:
                    raise ValueError(f'Duplicate audio: {rel}')
                seen.add(pcmhash)
                hashes[rel]=wavhash
                manifest.append(dict(file=rel,valve=valve,role='test' if partition=='test' else ('calibration' if cal[i] else 'fit'),
                                     sha256=wavhash,pcm_sha256=pcmhash))
        train_features=features(*mel_power(train,bank,hashes,data),'rms',0)
        test_features=features(*mel_power(test,bank,hashes,data),'rms',0)
        x=train_features[~cal].reshape(-1,320)
        scaler=StandardScaler().fit(x)
        fit=scaler.transform(x)
        calib=scaler.transform(train_features[cal].reshape(-1,320))
        xtest=scaler.transform(test_features.reshape(-1,320))
        for seed in (11,29,47,'PCA'):
            if seed=='PCA':
                model=PCA(n_components=16,svd_solver='full').fit(fit)
                def recon(x): return model.inverse_transform(model.transform(x))
            else:
                model=MLPRegressor(hidden_layer_sizes=(96,16,96),batch_size=128,max_iter=30,tol=0,n_iter_no_change=30,random_state=seed).fit(fit,fit)
                recon=model.predict
            cerrors=((recon(calib)-calib)**2).mean(1).reshape(-1,62)
            terrors=((recon(xtest)-xtest)**2).mean(1).reshape(-1,62)
            for rule in ('mean','top7'):
                calibration=aggregate(cerrors,rule)
                threshold=float(np.sort(calibration)[-5])
                scores=aggregate(terrors,rule)
                for clip,score in zip(test,scores):
                    rows.append(dict(valve=valve,model='PCA' if seed=='PCA' else 'AE',seed=seed,rule=rule,
                                     clip=clip.name,score=float(score),threshold=threshold,alert=int(score>threshold)))
        print('Blind scores finished:',valve,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    save(out/'blind_scores.csv',rows)
    save(out/'manifest.csv',manifest)
    lock={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ('blind_scores.csv','manifest.csv')}
    lock['protocol']=hashlib.sha256((BASE/'PROTOCOL.md').read_bytes()).hexdigest()
    (out/'before_labels.json').write_text(json.dumps(lock,indent=2)+'\n')

def evaluate(out):
    lock=json.loads((out/'before_labels.json').read_text())
    for name in ('blind_scores.csv','manifest.csv'):
        assert hashlib.sha256((out/name).read_bytes()).hexdigest()==lock[name]
    assert lock['protocol']==hashlib.sha256((BASE/'PROTOCOL.md').read_bytes()).hexdigest()
    import subprocess
    raw=subprocess.check_output(['curl','-fsSL','--max-time','45','--retry','2',LABEL_URL])
    assert hashlib.md5(raw).hexdigest()=='f16aaa185df9906e588864aaf7cb58ea'
    body=csv.reader(io.StringIO(raw.decode('utf-8-sig')))
    valve_section=False
    labels={}
    for line in body:
        if not line: continue
        if not line[0].strip().endswith('.wav'):
            valve_section=line[0].strip().lower()=='valve'
        elif valve_section:
            if len(line)<3: raise ValueError(line)
            name=line[0].strip()
            if name in labels: raise ValueError(f'Duplicate label {name}')
            labels[name]=int(line[2].strip())
    blind=read(out/'blind_scores.csv')
    assert len(blind)==940*8
    assert set(labels)=={r['clip'] for r in blind}
    assert set(labels.values())=={0,1}
    rows=[]
    for valve in IDS:
        for seed in ('11','29','47','PCA'):
            for rule in ('mean','top7'):
                part=[p for p in blind if (p['valve'],p['seed'],p['rule'])==(valve,seed,rule)]
                assert len(part)==TEST_N[valve]
                y=np.array([labels[p['clip']] for p in part],dtype=bool)
                s=np.array([float(p['score']) for p in part])
                a=np.array([int(p['alert']) for p in part],dtype=bool)
                assert np.array_equal(a,s>float(part[0]['threshold']))
                fpr,tpr,_=roc_curve(y,s,drop_intermediate=False)
                rows.append(dict(valve=valve,model=part[0]['model'],seed=seed,rule=rule,normal=int(sum(~y)),
                    anomaly=int(sum(y)),tp=int(sum(a&y)),fp=int(sum(a&~y)),ap=average_precision_score(y,s),
                    auc=roc_auc_score(y,s),recall=float(np.mean(a[y])),fpr=float(np.mean(a[~y])),
                    recall_at_5pct=float(max(tpr[fpr<=.05]))))
    save(out/'metrics.csv',rows)
    print('Verified publisher label checksum and matched all 940 labels to the frozen scores.')
    print('Checked 1,540 clips for exact waveform duplicates and overlap with development.')
    for v in ('macro',*IDS):
        for model in ('AE','PCA'):
            outrow=[v,model]
            for rule in ('mean','top7'):
                part=[r for r in rows if r['model']==model and r['rule']==rule and (v=='macro' or r['valve']==v)]
                outrow.append([round(mean(r[k] for r in part),4) for k in ('ap','recall','fpr','recall_at_5pct')])
            print(outrow)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('infer','evaluate'))
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    if a.mode=='infer': infer(a.data,a.out)
    else: evaluate(a.out)
