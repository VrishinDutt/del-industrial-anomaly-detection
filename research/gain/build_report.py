"""Build the offline report from saved, verified audit evidence."""
from pathlib import Path
import base64, html, io, json, os
R=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(R/'cache/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(R/'cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def table(rows,columns):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th scope="col">'+html.escape(c)+'</th>' for c in columns)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def main():
    m=pd.read_csv(R/'metrics.csv',dtype={'valve':str})
    macro=pd.read_csv(R/'macro.csv')
    per=pd.read_csv(R/'per_valve.csv',dtype={'valve':str})
    previous=pd.read_csv(R/'previous_audit_checks.csv')
    comparison=pd.read_csv(R/'v2_reproduction.csv',dtype={'valve':str})
    pc=pd.read_csv(R/'v2_prediction_comparison.csv',dtype={'valve':str})
    verification=json.loads((R/'verification.json').read_text())
    invariance=pd.read_csv(R/'rms_invariance.csv')
    amp=pd.read_csv(R/'amplitude_audit.csv')
    env=json.loads((R/'environment.json').read_text())
    def value(pipeline,model,method,gain,metric):
        return float(macro[(macro.pipeline==pipeline)&(macro.model==model)&(macro.method==method)&(macro.gain_db==gain)][metric].iloc[0])
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#233944','text.color':'#233944','axes.titleweight':'bold'})
    fig,axs=plt.subplots(2,2,figsize=(11.6,6.5),layout='constrained',sharex=True,sharey=True)
    for row,model in enumerate(['ae','pca']):
        for col,method in enumerate(['mean','top7']):
            ax=axs[row,col]
            for pipeline,color,marker,label in [('raw','#ae4b27','o','Raw input'),('rms005','#087f77','s','RMS matched to 0.05')]:
                ys=[100*value(pipeline,model,method,g,'fpr') for g in [-6,0,6]]
                ax.plot([-6,0,6],ys,color=color,marker=marker,lw=2,label=label)
                for x,y in zip([-6,0,6],ys):
                    ax.annotate(f'{y:.1f}%',(x,y),xytext=(0,8 if pipeline=='raw' else -17),textcoords='offset points',ha='center',fontsize=9,color=color)
            ax.set_title(f'{model.upper()} · '+('Whole-clip mean' if method=='mean' else 'Top-seven mean'),loc='left',pad=15)
            ax.set(xticks=[-6,0,6],xticklabels=['−6 dB','Original','+6 dB'],ylim=(0,70),yticks=[0,20,40,60],xlim=(-7.3,7.3))
            ax.grid(axis='y',alpha=.18)
            if col==0:ax.set_ylabel('Normal test clips alerted (%)')
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    fig.savefig(R/'frozen_false_alarms.png',dpi=170)
    buf=io.BytesIO();fig.savefig(buf,format='png',dpi=170);plt.close(fig)
    plot=base64.b64encode(buf.getvalue()).decode()
    original=[]
    for valve in ['00','02','04','06']:
        for pipeline in ['raw','rms005']:
            for model in ['ae','pca']:
                g=per[(per.valve==valve)&(per.pipeline==pipeline)&(per.model==model)&(per.gain_db==0)].set_index('method')
                original.append([valve,'Raw' if pipeline=='raw' else 'RMS 0.05',model.upper(),f'{g.loc["mean","ap"]:.4f}',f'{g.loc["top7","ap"]:.4f}',f'{g.loc["top7","ap"]-g.loc["mean","ap"]:+.4f}',f'{100*g.loc["mean","fpr"]:.2f}% → {100*g.loc["top7","fpr"]:.2f}%',f'{100*g.loc["mean","recall"]:.2f}% → {100*g.loc["top7","recall"]:.2f}%'])
    original_table=table(original,['Valve','Input','Model','Mean AP','Top-seven AP','AP change','False alarms: mean → top7','Recall: mean → top7'])
    checks=[]
    for row in previous.itertuples():
        ap=row.metric=='ap'
        checks.append(['AP' if ap else 'False alarms','Raw' if row.pipeline=='raw' else 'RMS 0.05',row.method,f'{row.gain_db:+d} dB',f'{row.expected:.3f}' if ap else f'{100*row.expected:.1f}%',f'{row.observed:.6f}' if ap else f'{100*row.observed:.3f}%',f'{row.delta:+.6f}' if ap else f'{100*row.delta:+.3f} pp','Matches stated rounding' if row.rounding_match else 'Differs; see investigation'])
    check_table=table(checks,['Check','Input','Score','Gain','Previous','This Mac','Difference','Comparison'])
    thresholds=m[m.gain_db==0].sort_values(['valve','pipeline','model','seed','method'])
    threshold_table=table([[r.valve,r.pipeline,r.model.upper(),str(r.seed) if r.model=='ae' else '—',r.method,f'{r.threshold:.9g}',f'{r.cal_alerts}/50'] for r in thresholds.itertuples()],['Valve','Input','Model','Seed','Score','Frozen threshold','Calibration alerts'])
    old_diff=pc[pc.decision_changed].groupby(['valve','model','method'],as_index=False).agg(changed_decisions=('decision_changed','sum'),max_score_delta=('score_delta',lambda s: float(abs(s).max())))
    old_diff.to_csv(R/'linux_decision_differences.csv',index=False)
    comparison_summary=table([[name,metric,f'{group.delta.abs().max():.9g}'] for (name,metric),group in comparison.groupby(['source','metric'])],['Saved reference','Quantity','Largest absolute difference'])
    initial=per[(per.pipeline=='raw')&(per.model=='ae')&(per.method=='top7')]
    rows=[]
    for valve in ['00','02','04','06']:
        g=initial[initial.valve==valve].set_index('gain_db')
        rows.append([valve,'100',*[f'{100*g.loc[gain,"fpr"]:.2f}% / {100*g.loc[gain,"recall"]:.2f}%' for gain in [-6,0,6]]])
    fpr_table=table(rows,['Valve','Unique normal clips','−6 dB: false alarms / recall','0 dB: false alarms / recall','+6 dB: false alarms / recall'])
    rmsmax=float(invariance.max_abs_score_delta.max())
    beyond=int(amp[(amp.pipeline=='raw')&(amp.gain_db==6)].samples_beyond_unit.sum())
    changed=int(pc.decision_changed.sum())
    template='''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>DEL Valve AAT · Recording-gain audit</title>
<style>
:root{color-scheme:light;--ink:#17303a;--muted:#52636b;--line:#d7dfdf;--paper:#faf9f4;--teal:#087f77;--rust:#ae4b27}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}header{background:#17303a;color:#fff;padding:54px max(24px,calc((100vw - 1160px)/2)) 44px}.eyebrow{text-transform:uppercase;letter-spacing:.16em;font-size:12px;font-weight:700;color:#a1d7cd}h1{font-size:clamp(32px,4.5vw,58px);line-height:1.1;max-width:900px;margin:18px 0}header p{max-width:860px;color:#dce5e6}.tag{display:inline-block;border:1px solid #607780;padding:4px 12px;border-radius:30px;font-size:12px;margin:8px 8px 0 0}nav{max-width:1208px;margin:auto;padding:17px 24px;display:flex;gap:22px;flex-wrap:wrap;border-bottom:1px solid var(--line)}a{color:var(--teal);text-underline-offset:3px}nav a{font-size:14px;font-weight:600}main{max-width:1208px;margin:auto;padding:12px 24px 72px}section{padding:26px 0 24px;border-bottom:1px solid var(--line)}h2{font-size:28px;line-height:1.25;margin:10px 0 22px;letter-spacing:-.025em}h3{font-size:19px;margin:24px 0 10px}p{max-width:940px}.lead{font-size:20px;line-height:1.5}.note{border-left:4px solid var(--teal);padding:10px 18px;background:#eef3ed}.warning{border-color:var(--rust);background:#faf0e6}.small,figcaption{font-size:13px;color:var(--muted)}.table-wrap{overflow:auto;margin:16px 0;border:1px solid var(--line);border-radius:6px;background:white}table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.45;white-space:nowrap}th{text-align:left;font-weight:600;background:#edf1ef;color:#314c56}td,th{padding:11px 13px;border-bottom:1px solid #e8ece9;font-variant-numeric:tabular-nums}tbody tr:hover{background:#f1f7f3}tbody tr:last-child td{border-bottom:0}.figure{background:#fff;border:1px solid var(--line);border-radius:6px;padding:18px;margin:24px 0}.figure img{display:block;width:100%;height:auto}figcaption{padding:10px 8px 0}figure{margin:0}.controls{display:flex;flex-wrap:wrap;gap:18px;align-items:end;padding:15px;background:#edf1ef;border-radius:6px}.controls label{display:flex;flex-direction:column;font-size:12px;font-weight:600;gap:5px}select{font:inherit;font-size:15px;color:var(--ink);background:#fff;padding:9px 34px 9px 10px;border:1px solid #a8b9bb;border-radius:4px;min-height:40px}button{font:inherit;font-size:14px;padding:9px 16px;border:1px solid #a8b9bb;border-radius:4px;background:white;color:var(--ink);cursor:pointer}summary{font-weight:600;cursor:pointer;padding:14px 0}details{border-top:1px solid var(--line);margin-top:16px}code,pre{font-family:ui-monospace,SFMono-Regular,monospace;font-size:13px}pre{background:#edf1ef;padding:18px;overflow:auto}footer{padding-top:24px;color:var(--muted);font-size:13px}.two{display:grid;grid-template-columns:1fr 1fr;gap:28px}.stat{font-size:28px;font-weight:650;letter-spacing:-.03em;color:var(--teal)}.stat-label{font-size:13px;color:var(--muted)}:focus-visible{outline:3px solid #be6b20;outline-offset:3px}@media(max-width:700px){header{padding:36px 20px}main{padding:8px 16px 48px}h2{font-size:24px}.two{grid-template-columns:1fr;gap:4px}.lead{font-size:18px}.figure{padding:8px}.controls{gap:12px}nav{gap:15px;padding:14px 16px}}@media print{nav,.controls,button{display:none}header{background:white;color:#17303a;padding:12px 0}header p{color:#52636b}main{max-width:none;padding:0}.table-wrap{overflow:visible}table{white-space:normal;font-size:9px}details{display:block}section{break-inside:avoid}a{color:inherit}body{background:white}h1{font-size:32px}.figure{break-inside:avoid}}
</style></head><body>
<header><div class="eyebrow">DEL · Acoustic anomaly testing · Development evidence</div>
<h1>Recording gain changes the raw detector’s false alarms.</h1>
<p>Matching every clip to RMS 0.05 keeps this simulated gain test stable while preserving the top-seven ranking gain. This reuses the four development valves: 00, 02, 04 and 06.</p>
<span class="tag">Offline · no server</span><span class="tag">879 unique test clips</span><span class="tag">Normal-only fitting & calibration</span><span class="tag">−6 / 0 / +6 dB</span>
</header>
<nav aria-label="Report sections"><a href="#summary">Findings</a><a href="#gain">Frozen false alarms</a><a href="#valves">Per-valve results</a><a href="#reproduction">Reproduction</a><a href="#methods">Method & evidence</a></nav>
<main>
<section id="summary"><h2>Executive Summary</h2>
<p class="lead">On this Mac, raw top-seven false alarms rise from <strong>11.50% at original gain</strong> to <strong>36.08% at −6 dB</strong> and <strong>44.33% at +6 dB</strong>, with calibration thresholds frozen. Matching clip RMS removes this uniform-gain sensitivity in the tested range: top-seven false alarms stay at <strong>12.00%</strong>.</p>
<div class="two"><div><div class="stat">0.589644 → 0.700532</div><div class="stat-label">Raw AE AP · whole-clip mean → top-seven mean</div></div><div><div class="stat">0.596011 → 0.706744</div><div class="stat-label">RMS-matched AE AP · whole-clip mean → top-seven mean</div></div></div>
<p>Top-seven ranking gains survive RMS matching; they are also present with PCA. This does not establish a neural-network-specific gain, physical fault localisation, noise robustness, or useful field detection. Frozen-threshold recall and false alarms vary by valve.</p>
<p class="note"><strong>These are the same four development valves, with normal training data from each valve.</strong> All four have already been evaluated. This is a controlled sensitivity analysis on exposed benchmark data, not a fresh validation set or unseen-valve transfer. Three seeds measure initialisation variation, not independent data replications.</p>
<p class="small">All headline AE values average the three seeds within each valve, then weight the four valves equally. PCA has one deterministic fit per valve. AP is average precision on the full official test split for each valve; scores are not pooled across valves. Sources: <a href="macro.csv">macro.csv</a>, <a href="per_valve.csv">per_valve.csv</a>.</p>
</section>
<section id="gain"><h2>Frozen thresholds expose the gain sensitivity</h2>
<p>Each pipeline, model and aggregation gets its own threshold from 50 unshifted normal calibration clips. The fifth-highest score is the threshold; only a strict exceedance alerts. Each has 4/50 calibration alerts. Test thresholds stay unchanged at all three gains.</p>
<figure class="figure"><img src="data:image/png;base64,@@PLOT@@" alt="Four panels compare raw and RMS-matched test false alarms at minus six, zero and plus six decibels, for AE and PCA with mean and top-seven scoring. Raw false alarms change with gain; RMS-matched lines stay flat."><figcaption>Equal-valve macro false alarm rates. The same 400 unique normal test clips are reused at each gain. AE values average three fits. No error bars are shown because seed spread does not estimate sampling uncertainty. <a href="metrics.csv">Every run’s counts</a> and <a href="frozen_false_alarms.png">figure</a>.</figcaption></figure>
<h3>Inspect each valve’s alarms and recall</h3>
<div class="controls"><label for="pipeline">Input pipeline<select id="pipeline"><option value="raw">Raw input</option><option value="rms005">RMS matched · 0.05</option></select></label><label for="model">Model<select id="model"><option value="ae">Autoencoder · 3 seeds</option><option value="pca">PCA · rank 16</option></select></label><label for="method">Clip score<select id="method"><option value="top7">Top-seven mean</option><option value="mean">Whole-clip mean</option></select></label><button id="reset" type="button">Reset view</button></div>
<div id="operating-table" aria-live="polite">@@FPR_TABLE@@</div><p id="selected-summary" class="small"></p>
<p class="small">False alarms = alerted normal clips / 100 unique normal clips per valve; recall = alerted anomalies / 119 anomalies for valve 00 or /120 for each other valve. AE percentages average seeds. Seed-run count totals use 300 normal decisions per valve over the same 100 clips; they do not triple the independent sample size.</p>
<details><summary>Show all 64 frozen thresholds</summary><p class="small">Calibration at original gain only. RMS matching has its own scaler, fit and calibration. No thresholds are recalibrated on shifted test clips.</p>@@THRESHOLDS@@</details>
</section>
<section id="valves"><h2>The ranking gain remains after matching RMS</h2>
<p>At original gain, compare both scoring rules on the same reconstruction errors. AP is threshold-free; the adjacent operating figures use the separately calibrated, frozen thresholds. Every valve, model and pipeline is included.</p>
@@ORIGINAL_TABLE@@
<p class="small">AE: mean across seeds 11, 29 and 47; PCA: one fit. Valve 00 has 219 test clips; the other valves each have 220. Test anomaly prevalence is 54.34% and 54.55%, respectively, which supplies the no-skill AP reference. Exact per-seed metrics and counts are in <a href="metrics.csv">metrics.csv</a>.</p>
<h3>RMS matching passes the uniform-gain invariance check</h3>
<p>Across both models, both scores and all valves, shifted RMS-matched scores differ from their unshifted counterparts by at most <strong>@@RMS_DELTA@@</strong>; <strong>zero alert decisions change</strong>. AP and recall are unchanged at displayed precision. The small residual score differences come from floating-point arithmetic. <a href="rms_invariance.csv">Inspect every run</a>.</p>
<p>Multiplying the whole waveform changes signal and background together, so it preserves their ratio. This audit tests recording level, not controlled signal-to-noise ratio, additive noise, frequency response, automatic gain control, clipping, or changes in physical fault severity. Matching RMS also removes absolute loudness information; these results do not prove that information is dispensable in a plant.</p>
</section>
<section id="reproduction"><h2>The saved v2 evidence explains the small reproduction differences</h2>
<p>The directory contains two saved v2 studies with the same clip partitions and scientific settings. <code>DEL-Valve-v2</code> was run on Linux/x86-64 with Python 3.12.14; <code>v2/</code> was run on this Mac. The current environment uses Python 3.12.16 and the same NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0 versions as the Linux study.</p>
<p class="note warning"><strong>This run reproduces the saved Mac v2 raw unshifted AP, AUC and confusion counts.</strong> It does not reproduce every digit of the earlier Linux AE run or every supplied rounded audit figure. Matching WAV hashes and fit/calibration membership rule out a changed population. PCA raw unshifted results agree across both saved references. CPU/BLAS numerical differences are the supported explanation for the small AE discrepancies; no cross-platform retraining experiment was performed to isolate their exact contribution.</p>
@@CHECKS@@
<p>The older four-valve raw AE AP is 0.589230 → 0.700375; this Mac gives 0.589644 → 0.700532. Across the 7,032 matched unshifted model/seed/method test decisions, <strong>@@CHANGED@@</strong> differ from the saved Linux decisions. This includes AE and PCA; see the per-run differences below. Supplied shifted-gain figures are rounded summaries without saved shifted scores in the inspected project, so their remaining numerical difference cannot be reconciled clip by clip.</p>
<p class="small">The supplied numbers remain visible as reproduction checks. <code>previous_audit_checks.csv</code> stores exact deltas, exact stated-rounding agreement, and a separately labelled 0.0015 absolute descriptive tolerance. That tolerance is not a statistical acceptance test. A tolerance match does not mean an exact reproduction.</p>
<details><summary>Show comparison against both saved v2 studies</summary>@@COMPARISON@@<p><a href="v2_reproduction.csv">All metric differences</a> · <a href="v2_prediction_comparison.csv">Matched Linux score and decision differences</a> · <a href="linux_decision_differences.csv">Decision differences by valve/model/score</a>.</p></details>
<p>The separate <code>v2/</code> study also reports a more conservative <code>primary05</code> threshold rule. This gain audit uses the fifth-highest continuity rule (<code>pilot08</code> there), as in <code>DEL-Valve-v2/PROTOCOL.md</code> and the requested 11.6% original-gain check. The rules must not be mixed when comparing false alarm rates.</p>
</section>
<section id="methods"><h2>Method, verification and reproducible evidence</h2>
<details open><summary>Waveform → features → reconstruction → frozen alert</summary>
<ol><li><strong>Same clips and roles.</strong> For each of 00, 02, 04 and 06, take the first 200 sorted official normal training clips. Indices 0, 4, 8, … calibrate (50); the remaining 150 fit. Evaluate all 879 official development test clips: 400 normal and 479 anomalous. Files and decoded PCM hashes are unique within this selected set; source/session independence is unresolved.</li>
<li><strong>Waveform interventions.</strong> Decode mono 16-bit 16 kHz PCM to float32 with division by 32768. Multiply test samples by 10<sup>gain/20</sup> (approximately 0.501187 or 1.995262). Raw passes this waveform through. RMS matching then multiplies the entire clip by 0.05 / sqrt(mean(samples²)), with RMS accumulated in float64 and the scale cast to float32. Fit and calibration use original gain. No zero-RMS clips were present. No samples are clipped, written to WAV, requantised, or restricted to [−1, 1]; +6 dB raw produces @@BEYOND@@ samples beyond unit amplitude across the selected test clips.</li>
<li><strong>Fixed features.</strong> Hann STFT, 1,024 samples, 512 hop, no boundary extension or padding; 64 log-Mel bands with a 10<sup>−10</sup> energy floor. Group five consecutive frames into 62 non-overlapping 320-feature blocks per clip. Discard incomplete context. Fit StandardScaler on normal fit blocks only, separately for each valve and pipeline.</li>
<li><strong>Separate normal-only fits.</strong> Dense ReLU AE 320→96→16→96→320; Adam, learning rate 0.001, batch 128, 30 epochs, seeds 11/29/47, one BLAS thread. Every AE reached the fixed epoch cap and emitted a convergence warning. PCA uses 16 full-SVD components on the same standardised fit blocks; no seed replication. Total: 24 AE fits and 8 PCA fits. Each model is shared by its two aggregation rules.</li>
<li><strong>Scores and calibration.</strong> Block score = mean squared reconstruction error across 320 standardised features. Clip score = mean of all 62 block errors, or mean of the seven largest. Each pipeline/valve/model/seed/score threshold = fifth-highest score among 50 normal calibration clips. Alert iff score &gt; threshold. Keep these 64 thresholds fixed across test gains.</li></ol>
</details>
<h3>Checks actually run</h3><p><strong>@@STATUS@@:</strong> independently recomputed all 192 metric rows and 42,192 test decisions, all 3,200 calibration scores and 64 frozen thresholds; matched all 1,679 WAV hashes and saved core partitions; recomputed 32 representative feature cases; checked RMS gain invariance, test population identity and original source-file hashes. Independent AP used sorted precision/recall increments; AUC used ranks. Full receipts: <a href="verification.json">verification.json</a>, <a href="feature_checks.csv">feature checks</a>, <a href="environment.json">environment and source hashes</a>.</p>
<p id="browser-status" class="small">Browser verification receipt: <a href="browser_qa.json">browser_qa.json</a>. The HTML embeds every plot and displayed result; linked CSVs and scripts remain alongside it. No network connection or server is needed.</p>
<h3>Run from the project root</h3><pre>./gain-audit/run.sh</pre>
<p class="small">Uses the existing <code>v2/.venv</code> and <code>v2/data</code> WAV cache by default. Completed keyed model and feature caches resume. If selected WAVs are missing, the wrapper invokes the project’s existing <code>DEL-Valve-v2/fetch_audio.py</code> into <code>gain-audit/audio-cache</code>. It does not download when the cached audio is present. To select another existing cache, set <code>DEL_GAIN_AUDIO=/path/to/data</code>.</p>
<p><a href="README.md">Audit README</a> · <a href="run_audit.py">Runner</a> · <a href="verify.py">Independent checks</a> · <a href="build_report.py">Report builder</a> · <a href="browser_qa.py">Offline browser checks</a> · <a href="wav_manifest.csv">WAV manifest</a> · <a href="amplitude_audit.csv">Amplitude evidence</a> · <a href="calibration_scores.csv">Calibration scores</a> · <a href="predictions.csv">All predictions</a>.</p>
<p class="small">Benchmark provenance: DCASE 2020 Task 2 / MIMII development valve audio, DOI <a href="https://doi.org/10.5281/zenodo.3678171">10.5281/zenodo.3678171</a>. Existing archive verification is retained in the project. Audio is subject to CC BY-NC-SA 4.0. This report makes no plant, session-independence, operational savings or production-readiness claim. Original evidence is unchanged.</p>
</section><footer>DEL Valve AAT · Gain audit · Built from measured local results · @@DATE@@</footer></main>
<script type="application/json" id="audit-data">@@DATA@@</script>
<script>
const audit=JSON.parse(document.getElementById('audit-data').textContent);
function render(){
 const input=document.getElementById('pipeline').value, model=document.getElementById('model').value, method=document.getElementById('method').value;
 const data=audit.filter(r=>r.pipeline===input&&r.model===model&&r.method===method);
 const wrapper=document.createElement('div');wrapper.className='table-wrap';
 const t=document.createElement('table'),head=t.createTHead().insertRow();
 ['Valve','Unique normal clips','−6 dB: false alarms / recall','0 dB: false alarms / recall','+6 dB: false alarms / recall'].forEach(s=>{const h=document.createElement('th');h.scope='col';h.textContent=s;head.append(h)});
 const body=t.createTBody();let fp=0,tp=0;
 for(const valve of ['00','02','04','06']){
  const tr=body.insertRow();[valve,'100',...[-6,0,6].map(g=>{const row=data.find(r=>r.valve===valve&&r.gain_db===g);return (100*row.fpr).toFixed(2)+'% / '+(100*row.recall).toFixed(2)+'%';})].forEach(s=>{tr.insertCell().textContent=s;});
 }
 wrapper.append(t);document.getElementById('operating-table').replaceChildren(wrapper);
 document.getElementById('selected-summary').textContent=(input==='raw'?'Raw input':'RMS matched to 0.05')+' · '+(model==='ae'?'AE; mean across seeds 11, 29, 47':'PCA; one deterministic fit')+' · '+(method==='top7'?'top-seven mean':'whole-clip mean')+'. Frozen thresholds at all three gains.';
}
for(const id of ['pipeline','model','method'])document.getElementById(id).addEventListener('change',render);
document.getElementById('reset').addEventListener('click',()=>{document.getElementById('pipeline').value='raw';document.getElementById('model').value='ae';document.getElementById('method').value='top7';render();});render();
</script></body></html>'''
    replacements={'@@PLOT@@':plot,'@@FPR_TABLE@@':fpr_table,'@@THRESHOLDS@@':threshold_table,'@@ORIGINAL_TABLE@@':original_table,
                  '@@RMS_DELTA@@':f'{rmsmax:.3g}','@@CHECKS@@':check_table,'@@CHANGED@@':str(changed),
                  '@@COMPARISON@@':comparison_summary,'@@BEYOND@@':str(beyond),'@@STATUS@@':verification['status'],
                  '@@DATE@@':env['utc'][:10],'@@DATA@@':per.to_json(orient='records',double_precision=15)}
    for token,value in replacements.items():template=template.replace(token,value)
    assert '@@' not in template
    (R/'START-HERE.html').write_text(template)
    # Preserve the complete per-valve gain/count tables on subsequent report builds.
    if (R/'resume_protected_state.json').exists():
        from complete_tables import finish_tables
        finish_tables()
    print(R/'START-HERE.html')

if __name__=='__main__':main()
