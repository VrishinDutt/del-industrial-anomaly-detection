"""Finish report tables from completed metrics, without downloads, features or model fits."""
from pathlib import Path
import hashlib,html,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
START='<!-- gain-audit per-valve tables: start -->'
END='<!-- gain-audit per-valve tables: end -->'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def table(headers,rows,identity):
    return '<div class="table-wrap" id="'+identity+'"><table><thead><tr>'+''.join('<th scope="col">'+html.escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def finish_tables():
    m=pd.read_csv(R/'metrics.csv',dtype={'valve':str})
    assert len(m)==192
    keys=['valve','pipeline','model','method']
    rebuilt=m.groupby(keys+['gain_db'],as_index=False)[['ap','auc','fpr','recall','fp','tp','normal_n','anomaly_n']].mean()
    saved=pd.read_csv(R/'per_valve.csv',dtype={'valve':str})
    joined=rebuilt.merge(saved,on=keys+['gain_db'],suffixes=('_new','_saved'),validate='one_to_one')
    assert len(joined)==96
    for metric in ['ap','auc','fpr','recall','fp','tp','normal_n','anomaly_n']:
        assert np.max(abs(joined[metric+'_new']-joined[metric+'_saved']))<1e-12,metric
    ap_records=[];alarm_records=[];ap_display=[];alarm_display=[]
    for identity,g in m.groupby(keys,sort=True):
        valve,pipeline,model,method=identity;common=dict(zip(keys,identity))
        seeds=sorted(g.seed.unique());expected=[11,29,47] if model=='ae' else [0]
        assert seeds==expected and len(g)==3*len(expected)
        assert g.groupby('seed').threshold.nunique().eq(1).all()
        ap=dict(**common,seeds=','.join(str(v) for v in seeds))
        alarm=dict(**common,unique_normal_clips=100,seed_runs=len(seeds),normal_decisions_per_gain=100*len(seeds))
        ar=[valve,'Raw' if pipeline=='raw' else 'RMS 0.05',model.upper(),method]
        fr=ar.copy()
        for gain,suffix in [(-6,'minus6'),(0,'original'),(6,'plus6')]:
            rows=g[g.gain_db==gain];assert len(rows)==len(seeds)
            assert rows.normal_n.eq(100).all()
            ap['ap_'+suffix]=float(rows.ap.mean());ap['auc_'+suffix]=float(rows.auc.mean())
            fp=int(rows.fp.sum());normal_n=int(rows.normal_n.sum());fpr=fp/normal_n
            alarm['fp_'+suffix]=fp;alarm['normal_decisions_'+suffix]=normal_n
            alarm['fpr_'+suffix]=fpr;alarm['recall_'+suffix]=float(rows.recall.mean())
            assert abs(fpr-rows.fpr.mean())<1e-14
            ar.append(f'{ap["ap_"+suffix]:.4f}')
            fr.append(f'{fp}/{normal_n} ({100*fpr:.2f}%)')
        ap_records.append(ap);alarm_records.append(alarm);ap_display.append(ar);alarm_display.append(fr)
    assert len(ap_records)==len(alarm_records)==32
    pd.DataFrame(ap_records).to_csv(R/'per_valve_gain_table.csv',index=False)
    pd.DataFrame(alarm_records).to_csv(R/'per_valve_false_alarm_table.csv',index=False)
    section=START+'''\n<details id="gain-ap-detail"><summary>Per-valve AP at every test gain</summary>
<p class="small">AP is averaged over AE seeds within each valve; PCA has one fit. These are the same test clips at each gain, with no pooling of scores across valves. <a href="per_valve_gain_table.csv">Exact AP and AUC table</a>.</p>'''+table(['Valve','Input','Model','Score','AP −6 dB','AP 0 dB','AP +6 dB'],ap_display,'per-valve-gain-table')+'''</details>
<details id="gain-fpr-detail"><summary>Per-valve false-alarm counts at frozen thresholds</summary>
<p class="small">Each valve has 100 unique normal test clips. AE counts sum decisions from three seeds over the same clips (300 decisions); PCA has 100 decisions. Seeds do not increase the independent sample size. Every seed retains its own normal-calibration threshold across gains. <a href="per_valve_false_alarm_table.csv">Exact counts, false-alarm rates and recall</a>.</p>'''+table(['Valve','Input','Model','Score','FP / normal decisions −6 dB','FP / normal decisions 0 dB','FP / normal decisions +6 dB'],alarm_display,'per-valve-fpr-table')+'</details>\n'+END
    report=R/'START-HERE.html';doc=report.read_text()
    if START in doc:
        a=doc.index(START);b=doc.index(END,a)+len(END);doc=doc[:a]+section+doc[b:]
    else:
        anchor='<details><summary>Show all 64 frozen thresholds</summary>'
        if anchor in doc:doc=doc.replace(anchor,section+'\n<details id="frozen-thresholds"><summary>Show all 64 frozen thresholds</summary>',1)
        else:
            anchor='<details id="frozen-thresholds">'
            assert anchor in doc,'Cannot locate insertion point; preserve report and review manually.'
            doc=doc.replace(anchor,section+'\n'+anchor,1)
    report.write_text(doc)
    # Compare directly to the current reference files, not just a prior comparison receipt.
    current=m[(m.pipeline=='raw')&(m.gain_db==0)]
    linux=pd.read_csv(R.parent/'DEL-Valve-v2/results/metrics.csv',dtype={'valve':str,'seed':str},keep_default_na=False)
    linux=linux[linux.plan=='original'].copy();linux['seed']=linux.seed.replace('n/a','0').astype(int);linux['model']=linux.model.str.lower()
    native=pd.read_csv(R.parent/'v2/results/all_metrics.csv',dtype={'id':str})
    native=native[(native.variant=='core')&(native.rule=='pilot08')&native.method.isin(['mean','top7'])].rename(columns={'id':'valve'})
    rows=[]
    for name,old in [('DEL-Valve-v2 (Linux saved)',linux),('v2 (Mac saved)',native)]:
        matched=current.merge(old,on=['valve','model','seed','method'],suffixes=('_audit','_v2'),validate='one_to_one');assert len(matched)==32
        for r in matched.to_dict('records'):
            for metric in ['ap','auc','fpr','recall','threshold','fp','tp','tn','fn']:
                delta=r[metric+'_audit']-r[metric+'_v2']
                if name=='v2 (Mac saved)':assert abs(delta)<(1e-6 if metric=='threshold' else 1e-12),(metric,delta)
                rows.append(dict(source=name,valve=r['valve'],model=r['model'],seed=r['seed'],method=r['method'],metric=metric,audit=r[metric+'_audit'],v2=r[metric+'_v2'],delta=delta))
    pd.DataFrame(rows).to_csv(R/'resume_v2_comparison.csv',index=False)
    protected=json.loads((R/'resume_protected_state.json').read_text())
    held=R.parent/'DEL_Valve_Heldout_Results.html'
    assert sha(held)==protected['heldout_sha256']
    for name,state in protected['models'].items():
        path=R/'models'/name
        assert path.stat().st_size==state['size'] and path.stat().st_mtime_ns==state['mtime_ns']
    result=dict(status='PASS',per_valve_rows_verified=96,ap_table_rows=32,false_alarm_table_rows=32,
                raw_unshifted_rows_compared_per_reference=32,mac_v2_ap_auc_confusion_counts_match=True,
                heldout_sha256_unchanged=protected['heldout_sha256'],model_checkpoints_untouched=len(protected['models']),
                fits_or_downloads_this_resume=0,threshold_stability_experiment_run=False,report_sha256=sha(report))
    (R/'resume_tables_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':finish_tables()
