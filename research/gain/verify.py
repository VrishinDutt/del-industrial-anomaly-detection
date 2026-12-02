"""Independent checks of every saved decision, metric, threshold, and paired population."""
from pathlib import Path
import hashlib, json, platform
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.stats import rankdata

R=Path(__file__).resolve().parent

def independent_ap(y,s):
    # Group tied score values, with no sklearn metric helper.
    order=np.argsort(-s,kind='stable');ys=y[order];ss=s[order]
    ends=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(ss)-1]
    tp=np.cumsum(ys)[ends];precision=tp/(ends+1)
    return float(np.sum(np.diff(np.r_[0,tp])*precision)/sum(y))

def main():
    m=pd.read_csv(R/'metrics.csv',dtype={'valve':str})
    p=pd.read_csv(R/'predictions.csv',dtype={'valve':str})
    c=pd.read_csv(R/'calibration_scores.csv',dtype={'valve':str})
    manifest=pd.read_csv(R/'wav_manifest.csv',dtype={'valve':str})
    amp=pd.read_csv(R/'amplitude_audit.csv',dtype={'valve':str})
    key=['valve','pipeline','model','seed','method']
    assert len(m)==192 and len(p)==42192 and len(c)==3200
    assert not p.duplicated(key+['gain_db','file']).any()
    assert len(manifest)==1679 and manifest.file.is_unique
    assert manifest.sha256.is_unique and manifest.pcm_sha256.is_unique
    assert set(m.valve)=={'00','02','04','06'} and set(m.pipeline)=={'raw','rms005'}
    assert set(m[m.model=='ae'].seed)=={11,29,47} and set(m[m.model=='pca'].seed)=={0}
    assert m.groupby(key).threshold.nunique().eq(1).all()
    assert m.cal_alerts.eq(4).all()
    assert np.isfinite(m.select_dtypes('number')).all().all()
    max_ap=max_auc=max_error_reduction=0.
    for keys, group in p.groupby(key+['gain_db']):
        filt=np.ones(len(m),dtype=bool)
        for col,value in zip(key+['gain_db'],keys):filt &= (m[col]==value)
        row=m[filt].iloc[0]
        y=group.label.to_numpy();s=group.score.to_numpy();a=s>row.threshold
        assert np.array_equal(a.astype(int),group.alert)
        fp=int(a[y==0].sum());tp=int(a[y==1].sum())
        assert (fp,tp)==(row.fp,row.tp)
        assert row.tn==sum(y==0)-fp and row.fn==sum(y==1)-tp
        assert abs(row.fpr-fp/sum(y==0))<1e-14 and abs(row.recall-tp/sum(y==1))<1e-14
        ap=independent_ap(y,s)
        ranks=rankdata(s)
        n0=sum(y==0);n1=sum(y==1)
        auc=(ranks[y==1].sum()-n1*(n1+1)/2)/(n0*n1)
        max_ap=max(max_ap,abs(ap-row.ap));max_auc=max(max_auc,abs(auc-row.auc))
        assert abs(ap-row.ap)<1e-12 and abs(auc-row.auc)<1e-12
        normal=c.copy()
        for col,value in zip(key,keys[:-1]):normal=normal[normal[col]==value]
        threshold=np.sort(normal.score.to_numpy())[-5]
        assert abs(threshold-row.threshold)<1e-14
        assert (normal.score>threshold).sum()==4
        wanted=manifest[(manifest.valve==keys[0])&(manifest.role=='test')]
        assert set(zip(wanted.file,wanted.label))==set(zip(group.file,group.label))
    for valve in ['00','02','04','06']:
        v=manifest[manifest.valve==valve]
        train=sorted(v[v.role!='test'].file)
        assert len(train)==200
        assert set(train[::4])==set(v[v.role=='calibration'].file)
        assert (v[v.role!='test'].label==0).all()
    # Reconstruct all aggregate scores using a full sort rather than np.partition.
    for file in (R/'errors').glob('*.npz'):
        valve,pipeline,kind,seed=file.stem.split('_');seed=int(seed)
        with np.load(file) as data:
            for method in ['mean','top7']:
                cp=c[(c.valve==valve)&(c.pipeline==pipeline)&(c.model==kind)&(c.seed==seed)&(c.method==method)]
                for gain in [-6,0,6]:
                    ep=data[f'test_{gain:+d}']
                    assert ep.shape==(219 if valve=='00' else 220,62)
                    scores=np.mean(ep,1) if method=='mean' else np.mean(np.sort(ep,axis=1)[:,-7:],1)
                    actual=p[(p.valve==valve)&(p.pipeline==pipeline)&(p.model==kind)&(p.seed==seed)&(p.method==method)&(p.gain_db==gain)].set_index('file').loc[data['files']].score.to_numpy()
                    d=float(abs(scores-actual).max());max_error_reduction=max(max_error_reduction,d)
                    assert d<2e-5
                ce=data['cal'];cs=np.mean(ce,1) if method=='mean' else np.mean(np.sort(ce,axis=1)[:,-7:],1)
                assert np.max(abs(cs-cp.set_index('file').loc[data['cal_files']].score.to_numpy()))<2e-5
    # A shifted copy is the same test clip, with every threshold frozen.
    invariant=[]
    for keys,g in p[p.pipeline=='rms005'].groupby(key):
        score=g.pivot(index='file',columns='gain_db',values='score')
        alert=g.pivot(index='file',columns='gain_db',values='alert')
        delta=max(float(abs(score[-6]-score[0]).max()),float(abs(score[6]-score[0]).max()))
        changed=int(((alert[-6]!=alert[0])|(alert[6]!=alert[0])).sum())
        invariant.append(dict(zip(key,keys),max_abs_score_delta=delta,changed_alerts=changed))
    invariants=pd.DataFrame(invariant);invariants.to_csv(R/'rms_invariance.csv',index=False)
    assert invariants.changed_alerts.sum()==0
    assert invariants.max_abs_score_delta.max()<1e-4
    assert np.max(abs(amp[amp.pipeline=='rms005'].output_rms-.05))<1e-8
    assert ((amp[amp.role!='test'].gain_db)==0).all()
    # Independently recompute representative WAV features, including existing-cache reads.
    import run_audit as runner
    env=json.loads((R/'environment.json').read_text());data_root=Path(env['data'])
    feature_samples=[]
    for valve in ['00','02','04','06']:
        for partition in ['train','test']:
            rows=manifest[(manifest.valve==valve)&((manifest.role=='test') if partition=='test' else (manifest.role!='test'))]
            rows=rows.sort_values(['label','file']) if partition=='test' else rows.sort_values('file')
            row=rows.iloc[0];rate,pcm=wavfile.read(data_root/row.file)
            assert hashlib.sha256((data_root/row.file).read_bytes()).hexdigest()==row.sha256
            for pipeline in ['raw','rms005']:
                for gain in ([-6,0,6] if partition=='test' else [0]):
                    signal,_=runner.prepare_signal(pcm,pipeline,gain)
                    recomputed=runner.blocks(signal)
                    with np.load(R/'cache'/f'{valve}_{partition}_{pipeline}_{gain:+d}.npz') as cache:
                        difference=float(abs(recomputed-cache['features'][0]).max())
                        assert difference==0
                    feature_samples.append(dict(valve=valve,partition=partition,pipeline=pipeline,gain_db=gain,max_feature_delta=difference))
    pd.DataFrame(feature_samples).to_csv(R/'feature_checks.csv',index=False)
    # All Mac-v2 raw unshifted metrics must reproduce, allowing float32 summation only.
    compare=pd.read_csv(R/'v2_reproduction.csv')
    native=compare[compare.source=='v2 (Mac saved)']
    assert native[native.metric.isin(['tp','fp','tn','fn'])].delta.eq(0).all()
    assert native[native.metric.isin(['ap','auc'])].delta.abs().max()<1e-12
    assert native[native.metric=='threshold'].delta.abs().max()<1e-6
    # Rebuild summaries independently from full prediction groups.
    per=pd.read_csv(R/'per_valve.csv',dtype={'valve':str})
    macro=pd.read_csv(R/'macro.csv')
    for _,r in macro.iterrows():
        subset=m[(m.pipeline==r.pipeline)&(m.model==r.model)&(m.method==r.method)&(m.gain_db==r.gain_db)]
        for metric in ['ap','auc','fpr','recall']:
            assert abs(subset.groupby('valve')[metric].mean().mean()-r[metric])<1e-12
    for path,digest in env['source_hashes'].items():
        assert runner.sha(R.parent/path)==digest
    receipt=dict(status='PASS',platform=platform.platform(),metrics_checked=len(m),prediction_decisions_checked=len(p),
                 calibration_scores_checked=len(c),wav_manifest_files=len(manifest),feature_samples_checked=len(feature_samples),
                 max_ap_recompute_delta=max_ap,max_auc_recompute_delta=max_auc,max_reduction_delta=max_error_reduction,
                 rms_max_score_delta=float(invariants.max_abs_score_delta.max()),rms_changed_alerts=int(invariants.changed_alerts.sum()),
                 mac_v2_raw_count_differences=0,source_evidence_unchanged=True,
                 limitations='Matched development-valve sensitivity; no new valves, sessions, field data or noise/SNR evaluation.')
    (R/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
