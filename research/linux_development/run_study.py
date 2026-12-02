"""Audit the selected archive entries and run the frozen paired study."""
import argparse
import csv
import hashlib
import platform
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from scipy.io import wavfile
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, average_precision_score, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from pilot_reference import load_clips, SEEDS

IDS = ('00', '02', '04', '06')

def save(out, name, rows):
    with (out/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def audit(root, out):
    files=sorted(root.glob('valve/*/*.wav'))
    rows=[]
    seen={}
    for f in files:
        rel=f.relative_to(root)
        match=re.fullmatch(r'(normal|anomaly)_id_(00|02|04|06)_(\d+)\.wav',f.name)
        if not match:
            raise ValueError(f'Unexpected filename {rel}')
        label, valve, index=match.groups()
        rate, x=wavfile.read(f)
        if rate!=16000 or x.shape!=(160000,) or x.dtype!=np.int16:
            raise ValueError(f'Unexpected PCM format {rel}')
        roots=hashlib.sha256(x.astype('<i2',copy=False).tobytes()).hexdigest()
        if roots in seen:
            raise ValueError(f'Duplicate decoded PCM: {seen[roots]} and {rel}')
        seen[roots]=rel
        y=x.astype(np.float64)/32768
        rows.append(dict(file=rel,partition=f.parent.name,label=label,valve=valve,index=index,rate=rate,
                         samples=len(x),channels=1,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                         pcm_sha256=roots,rms=float(np.sqrt(np.mean(y*y))),peak=float(np.max(np.abs(y))),
                         clipped=int(np.count_nonzero((x==-32768)|(x==32767))),
                         zero_fraction=float(np.mean(x==0))))
    if len(rows)!=1679:
        raise ValueError(f'Expected 1679 clips, observed {len(rows)}')
    save(out,'audio_audit.csv',rows)
    return rows

def fit_eval(valve, plan, train, test, train_x, test_x, y, out, cases):
    ids=np.arange(200)
    cal=(ids%4==0) if plan=='original' else (ids>=150)
    scaler=StandardScaler().fit(train_x[~cal].reshape(-1,320))
    features=scaler.transform(train_x.reshape(-1,320)).reshape(train_x.shape)
    fit_x=features[~cal].reshape(-1,320)
    cal_x=features[cal].reshape(-1,320)
    tst_x=scaler.transform(test_x.reshape(-1,320))
    metrics, predictions, split=[] , [], []
    for n, p in enumerate(train):
        split.append(dict(valve=valve,plan=plan,file=f'valve/train/{p.name}',role='calibration' if cal[n] else 'fit'))
    for p in test:
        split.append(dict(valve=valve,plan=plan,file=f'valve/test/{p.name}',role='test'))
    models=[('AE', str(s), MLPRegressor(hidden_layer_sizes=(96,16,96), max_iter=30,
             tol=0,n_iter_no_change=30,batch_size=128,random_state=s)) for s in SEEDS]
    if plan=='original':
        models.append(('PCA','n/a',PCA(n_components=16,svd_solver='full')))
    for name, seed, model in models:
        start=time.perf_counter()
        if name=='AE':
            model.fit(fit_x,fit_x)
            recon=model.predict
        else:
            model.fit(fit_x)
            recon=lambda x:model.inverse_transform(model.transform(x))
        fit_seconds=time.perf_counter()-start
        cal_error=((recon(cal_x)-cal_x)**2).mean(1).reshape(50,-1)
        err=((recon(tst_x)-tst_x)**2).mean(1).reshape(len(test),-1)
        assert err.shape[1]==62
        alerts=[]
        for method in ['mean','top7']:
            reduce=(lambda e:e.mean(axis=1)) if method=='mean' else (lambda e:np.partition(e,-7,axis=1)[:,-7:].mean(axis=1))
            cal_scores=reduce(cal_error)
            scores=reduce(err)
            threshold=np.sort(cal_scores)[-5]
            flagged=scores>threshold
            alerts.append((scores,threshold,flagged))
            tp=int(sum(flagged & y)); fp=int(sum(flagged & ~y))
            fpr,tpr,_=roc_curve(y,scores,drop_intermediate=False)
            metrics.append(dict(valve=valve,plan=plan,model=name,seed=seed,method=method,
                tp=tp,fp=fp,tn=int(sum(~y))-fp,fn=int(sum(y))-tp,recall=tp/sum(y),fpr=fp/sum(~y),
                precision=tp/(tp+fp) if tp+fp else 0,prevalence=float(np.mean(y)),
                ap=average_precision_score(y,scores),auc=roc_auc_score(y,scores),
                recall_at_5pct=max(tpr[fpr<=.05]),partial_auc_at_5pct=roc_auc_score(y,scores,max_fpr=.05),
                threshold=float(threshold),cal_alerts=int(sum(cal_scores>threshold)),fit_seconds=fit_seconds,
                epochs=model.n_iter_ if name=='AE' else '',last_loss=model.loss_curve_[-1] if name=='AE' else ''))
            predictions.extend(dict(valve=valve,plan=plan,model=name,seed=seed,method=method,
                file=p.name,label=int(actual),score=float(value),alert=int(alert))
                for p,actual,value,alert in zip(test,y,scores,flagged))
        if valve=='00' and plan=='original' and seed=='11':
            for desc, mask in [('Rescued anomaly',y & ~alerts[0][2] & alerts[1][2]),
                               ('Lost anomaly',y & alerts[0][2] & ~alerts[1][2]),
                               ('New false alert',~y & ~alerts[0][2] & alerts[1][2])]:
                for i in np.flatnonzero(mask)[:1]:
                    draw_case(out, test[i], test_x[i], err[i], desc)
                    cases.append(dict(file=test[i].name,description=desc,
                        baseline=float(alerts[0][0][i]),alternative=float(alerts[1][0][i]),
                        mean_threshold=float(alerts[0][1]),top_threshold=float(alerts[1][1])))
    return metrics,predictions,split

def draw_case(out,path,blocks,err,label):
    _, signal=wavfile.read(path)
    fig,axes=plt.subplots(3,1,figsize=(8,5),sharex=True,layout='constrained')
    axes[0].plot(np.arange(0,len(signal),10)/16000,signal[::10]/32768,linewidth=.5,color='#365e4e')
    axes[0].set_ylabel('Amplitude')
    axes[1].imshow(blocks.reshape(-1,64).T,extent=(0,9.92,0,64),aspect='auto',origin='lower',cmap='magma')
    axes[1].set_ylabel('Mel band')
    top=np.argsort(err)[-7:]
    axes[2].bar(np.arange(62)*.16+.096,err,width=.145,color=['#a46043' if i in top else '#365e4e' for i in range(62)])
    axes[2].set(xlim=(0,10),xlabel='Time (seconds)',ylabel='Block MSE')
    fig.suptitle(label+' · '+path.stem)
    fig.savefig(out/(path.stem+'.png'),dpi=150)
    plt.close(fig)

def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    audit_rows=audit(root,out)
    rows,preds,splits,cases=[],[],[],[]
    for valve in IDS:
        train=sorted((root/'valve/train').glob(f'normal_id_{valve}_*.wav'))
        normal=sorted((root/'valve/test').glob(f'normal_id_{valve}_*.wav'))
        anomaly=sorted((root/'valve/test').glob(f'anomaly_id_{valve}_*.wav'))
        if (len(train),len(normal),len(anomaly))!=(200,100,119 if valve=='00' else 120):
            raise ValueError(f'Unexpected counts for {valve}')
        test=normal+anomaly
        y=np.array([False]*len(normal)+[True]*len(anomaly))
        started=time.perf_counter()
        tr,te=load_clips(train),load_clips(test)
        print(valve, 'feature seconds',round(time.perf_counter()-started,2),flush=True)
        for plan in ['original'] if valve=='00' else ['original','contiguous']:
            m,p,s=fit_eval(valve,plan,train,test,tr,te,y,out,cases)
            rows.extend(m); preds.extend(p); splits.extend(s)
        save(out,'metrics.csv',rows)
        save(out,'predictions.csv',preds)
        save(out,'split.csv',splits)
        save(out,'cases.csv',cases)
    (out/'environment.txt').write_text(f'Python {platform.python_version()}\nNumPy {np.__version__}\nSciPy {scipy.__version__}\nscikit-learn {sklearn.__version__}\nmatplotlib {matplotlib.__version__}\n{platform.platform()}\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    run(a.data,a.out)
