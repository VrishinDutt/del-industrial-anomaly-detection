"""Paired development-set audit for sensitivity to digital recording gain."""
import argparse
import csv
import hashlib
import platform
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.io import wavfile
from scipy.signal import stft
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from pilot_reference import mel_filters

IDS = ('00','02','04','06')
SEEDS = (11,29,47)
GAINS = (0,-6,6)
TARGET = 0.05

def mel_power(files, filters, hashes, root):
    power, rms = [], []
    for file in files:
        rel = str(file.relative_to(root))
        if hashlib.sha256(file.read_bytes()).hexdigest() != hashes[rel]:
            raise ValueError(f'Audio changed since v2: {rel}')
        rate, pcm = wavfile.read(file)
        if rate != 16000 or pcm.shape != (160000,) or pcm.dtype != np.int16:
            raise ValueError(f'Unexpected clip: {rel}')
        signal = pcm.astype(np.float32)/32768
        amplitude = float(np.sqrt(np.mean(signal.astype(np.float64)**2)))
        if amplitude <= 0:
            raise ValueError(f'Silent clip: {rel}')
        _, _, spectrum = stft(signal,fs=rate,nperseg=1024,noverlap=512,boundary=None,padded=False)
        power.append((filters @ (abs(spectrum)**2)).T[:310].reshape(62,320))
        rms.append(amplitude)
    return np.stack(power), np.array(rms)

def features(power, rms, mode, db):
    gain = 10**(db/20)
    if mode == 'raw':
        factor = np.full(len(rms),gain)
    else:
        factor = (TARGET/(rms*gain))*gain
    return np.log(np.maximum(power*(factor.astype(np.float32)**2)[:,None,None],1e-10))

def save(path, rows):
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def aggregate(error, kind):
    if kind == 'mean':
        return error.mean(1)
    return np.partition(error,-7,axis=1)[:,-7:].mean(1)

def audit(root, v2, out):
    with v2.open() as handle:
        hashes={r['file']:r['sha256'] for r in csv.DictReader(handle)}
    assert len(hashes)==1679
    out.mkdir(parents=True,exist_ok=True)
    bank=mel_filters()
    rows,predictions=[],[]
    for valve in IDS:
        train=sorted((root/'valve/train').glob(f'normal_id_{valve}_*.wav'))
        normal=sorted((root/'valve/test').glob(f'normal_id_{valve}_*.wav'))
        abnormal=sorted((root/'valve/test').glob(f'anomaly_id_{valve}_*.wav'))
        assert (len(train),len(normal),len(abnormal))==(200,100,119 if valve=='00' else 120)
        test=normal+abnormal
        y=np.array([False]*len(normal)+[True]*len(abnormal))
        cal=np.arange(200)%4==0
        trainp, trainr=mel_power(train,bank,hashes,root)
        testp, testr=mel_power(test,bank,hashes,root)
        for mode in ('raw','rms'):
            x=features(trainp,trainr,mode,0)
            fit_x=x[~cal].reshape(-1,320)
            scaler=StandardScaler().fit(fit_x)
            fit=scaler.transform(fit_x)
            calib=scaler.transform(x[cal].reshape(-1,320))
            inputs={db:features(testp,testr,mode,db) for db in GAINS}
            if mode=='rms':
                assert all(np.array_equal(inputs[0],inputs[db]) for db in GAINS)
            scaled={db:scaler.transform(x.reshape(-1,320)) for db,x in inputs.items()}
            for seed in (*SEEDS,'PCA'):
                if seed=='PCA':
                    model=PCA(n_components=16,svd_solver='full').fit(fit)
                    def recon(x):
                        return model.inverse_transform(model.transform(x))
                else:
                    model=MLPRegressor(hidden_layer_sizes=(96,16,96),batch_size=128,max_iter=30,
                           tol=0,n_iter_no_change=30,random_state=seed).fit(fit,fit)
                    recon=model.predict
                error=lambda x:((recon(x)-x)**2).mean(axis=1).reshape(-1,62)
                cal_error=error(calib)
                errors={db:error(x) for db,x in scaled.items()}
                for rule in ('mean','top7'):
                    threshold=float(np.sort(aggregate(cal_error,rule))[-5])
                    clean_scores=aggregate(errors[0],rule)
                    clean_alert=clean_scores>threshold
                    for db in GAINS:
                        scores=aggregate(errors[db],rule)
                        alert=scores>threshold
                        fpr,tpr,_=roc_curve(y,scores,drop_intermediate=False)
                        row=dict(valve=valve,mode=mode,model='PCA' if seed=='PCA' else 'AE',
                          seed=seed,rule=rule,test_gain_db=db,threshold=threshold,
                          cal_alerts=int(sum(aggregate(cal_error,rule)>threshold)),
                          ap=average_precision_score(y,scores),auc=roc_auc_score(y,scores),
                          recall=float(np.mean(alert[y])),fpr=float(np.mean(alert[~y])),
                          recall_at_5pct=float(max(tpr[fpr<=.05])),
                          normal_flips=int(sum((alert!=clean_alert)&~y)),
                          anomaly_flips=int(sum((alert!=clean_alert)&y)))
                        rows.append(row)
                        for file, truth, score, flag in zip(test,y,scores,alert):
                            predictions.append(dict(valve=valve,mode=mode,model=row['model'],seed=seed,rule=rule,
                                test_gain_db=db,file=file.name,label=int(truth),score=float(score),alert=int(flag)))
        print('Completed valve',valve,flush=True)
        save(out/'metrics.csv',rows)
        save(out/'predictions.csv',predictions)
    (out/'environment.txt').write_text(f'Python {platform.python_version()}\nNumPy {np.__version__}\nSciPy {scipy.__version__}\nscikit-learn {sklearn.__version__}\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','v2_audio_audit','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    audit(a.data,a.v2_audio_audit,a.output)
