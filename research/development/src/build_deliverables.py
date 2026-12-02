"""Build the human-facing DEL checkpoint from executed prediction rows."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,base64,html,shutil,sys,hashlib,subprocess,time
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import wavfile
from sklearn.metrics import roc_curve
import joblib,nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
sys.path.insert(0,str(Path(__file__).parent));import experiment as ex
R=ex.R;O=R/'results';F=R/'figures'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'savefig.dpi':150})
BLUE='#1768ac';RED='#b84432'
def img(p):return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
def table(df):return df.to_html(index=False,border=0,float_format=lambda x:f'{x:.3f}',classes='metrics')
def savefig(fig,name):
 fig.savefig(F/f'{name}.png',bbox_inches='tight');fig.savefig(F/f'{name}.pdf',bbox_inches='tight');plt.close(fig)
CSS='''body{margin:0;color:#172b35;background:#f6f5f0;font:17px/1.6 system-ui,sans-serif}main{max-width:1060px;margin:auto;padding:44px 28px 90px}h1{font-size:42px;line-height:1.12;letter-spacing:-1.1px;max-width:900px}h2{margin-top:46px;font-size:27px;line-height:1.25}h3{font-size:20px}a{color:#135e8c}nav{display:flex;gap:18px;flex-wrap:wrap;border-bottom:1px solid #ccc;padding-bottom:18px}p{max-width:900px}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}th,td{text-align:right;padding:9px 10px;border-bottom:1px solid #ccd2d3}th:first-child,td:first-child{text-align:left}th{background:#e8edef}code,pre{font:14px/1.6 ui-monospace,monospace;background:#e8edef}pre{padding:18px;overflow:auto}details{margin:20px 0}summary{cursor:pointer;font-weight:650}small,.muted{color:#53656b}.callout{border-left:4px solid #1768ac;padding:8px 20px;background:#eaf0f2}.warning{border-color:#b84432}article{padding:26px 0;border-bottom:1px solid #ccc}audio{width:100%}.scroll{overflow:auto}.eyebrow{text-transform:uppercase;letter-spacing:2px;font-size:12px;font-weight:700}button,select,input{font:inherit;padding:8px}button{cursor:pointer}.timeline{position:relative}.cursor{position:absolute;top:0;bottom:0;width:2px;background:#d32721;pointer-events:none}.legend{color:#1768ac}@media(max-width:650px){main{padding:24px 18px}h1{font-size:32px}table{font-size:12px}}@media print{nav,button,input{display:none}body{background:white}main{padding:0}article{break-inside:avoid}}'''
def page(title,body):return f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style><main><nav><a href="START_HERE.html">Start here</a><a href="listen.html">Listen along</a><a href="walkthrough.html">Walkthrough</a><a href="faculty_brief.html">Faculty brief</a><a href="evidence.html">Evidence & runs</a></nav>{body}</main></html>'
def build():
 m=pd.read_csv(O/'all_metrics.csv',dtype={'id':str});p=pd.read_csv(O/'all_predictions.csv',dtype={'id':str});audit=pd.read_csv(O/'audio_audit.csv',dtype={'id':str})
 core=m[(m.variant=='core')&(m.rule=='primary05')&m.method.isin(['mean','top7'])]
 a=core[core.model=='ae'];means=a.groupby(['id','method'])[['recall','fpr','ap','auc']].mean().reset_index();means.to_csv(O/'core_id_seedmeans.csv',index=False)
 paired=m[m.method.isin(['mean','top7'])].pivot(index=['variant','id','model','seed','rule'],columns='method',values=['recall','fpr','ap','auc']).reset_index()
 pairrows=[]
 for keys,g in m[m.method.isin(['mean','top7'])].groupby(['variant','id','model','seed','rule']):
  g=g.set_index('method');row=dict(zip(['variant','id','model','seed','rule'],keys))
  row.update({f'delta_{c}':float(g.loc['top7',c]-g.loc['mean',c]) for c in ['recall','fpr','ap','auc']});pairrows.append(row)
 pairdf=pd.DataFrame(pairrows);pairdf.to_csv(O/'paired_changes.csv',index=False)
 macro=core.groupby(['model','method'])[['recall','fpr','ap','auc']].mean().reset_index();macro.to_csv(O/'macro_core.csv',index=False)
 # Same seeds repeated per ID; deterministic PCA appears once. Macro weighting equal IDs.
 aa=macro[macro.model=='ae'].set_index('method');delta=float(aa.loc['top7','recall']-aa.loc['mean','recall']);apdelta=float(aa.loc['top7','ap']-aa.loc['mean','ap'])
 d=pairdf[(pairdf.variant=='core')&(pairdf.model=='ae')&(pairdf.rule=='primary05')].groupby('id')[['delta_recall','delta_fpr','delta_ap']].mean()
 consistent=bool((d.loc[['02','04','06'],'delta_recall']>0).all() and (d.delta_fpr<=.02+1e-12).all() and delta>=.02)
 verdict='The predeclared consistency criterion is met descriptively.' if consistent else ('No useful macro operating-recall improvement at the primary frozen threshold.' if delta<=0 else 'The gain is a trade-off; the predeclared consistency criterion is not met.')
 conclusion=f'Top-seven changes macro recall from {aa.loc["mean","recall"]:.1%} to {aa.loc["top7","recall"]:.1%}, with false alarms changing from {aa.loc["mean","fpr"]:.1%} to {aa.loc["top7","fpr"]:.1%}. Macro AP changes from {aa.loc["mean","ap"]:.3f} to {aa.loc["top7","ap"]:.3f}. {verdict}'
 (O/'conclusion.json').write_text(json.dumps(dict(conclusion=conclusion,consistent_criterion=consistent,delta_recall=delta,delta_ap=apdelta),indent=2))
 # paired metric plot per ID
 fig,axs=plt.subplots(1,3,figsize=(12,3.7))
 for ax,col,title in zip(axs,['recall','fpr','ap'],['Recall at frozen threshold','False-alarm rate on test normals','Average precision (ranking)']):
  for method,color,marker in [('mean',BLUE,'o'),('top7',RED,'s')]:
   z=means[means.method==method];ax.plot(z.id,z[col],marker=marker,label=method,color=color)
  ax.set_title(title,fontsize=11);ax.set_xlabel('Valve ID');ax.set_ylim(bottom=0);ax.grid(alpha=.2)
 axs[0].legend();fig.suptitle('Same AE per pair; seed means, no independent seed replication',fontsize=13);fig.tight_layout();savefig(fig,'paired_metrics')
 # low FPR diagnostic, seed11 only; independent curves per ID
 fig,axs=plt.subplots(1,4,figsize=(12,3.7),sharey=True)
 for ax,id in zip(axs,ex.IDS):
  for method,color in [('mean',BLUE),('top7',RED)]:
   z=p[(p.variant=='core')&(p.model=='ae')&(p.seed==11)&(p.rule=='primary05')&(p.id==id)&(p.method==method)]
   fpr,tpr,_=roc_curve(z.label,z.score,drop_intermediate=False);ax.step(fpr,tpr,where='post',color=color,label=method)
   r=a[(a.id==id)&(a.seed==11)&(a.method==method)].iloc[0];ax.plot(r.fpr,r.recall,'o' if method=='mean' else 's',color=color)
  ax.set(xlim=(0,.1),ylim=(0,1),xlabel='False-alarm rate',title=f'ID {id}');ax.grid(alpha=.2)
 axs[0].set_ylabel('Anomaly recall');axs[0].legend(fontsize=9);fig.suptitle('Retrospective low-FPR ROC; markers are frozen-calibration decisions (seed 11)');fig.tight_layout();savefig(fig,'low_fpr')
 # one-factor sensitivities
 s=m[(m.model=='ae')&(m.rule=='primary05')&m.method.isin(['mean','top7'])].groupby(['variant','method'])[['recall','fpr','ap']].mean().reset_index();s.to_csv(O/'sensitivity_summary.csv',index=False)
 ab=m[(m.variant=='core')&(m.model=='ae')&(m.rule=='primary05')].groupby(['k','method'])[['recall','fpr','ap']].mean().reset_index();ab.to_csv(O/'aggregation_ablation.csv',index=False)
 fig,axs=plt.subplots(1,2,figsize=(10,3.5))
 for method,color in [('mean',BLUE),('top7',RED)]:
  z=s[s.method==method];axs[0].plot(z.variant,z.recall,'o-',label=method,color=color);axs[1].plot(z.variant,z.fpr,'o-',label=method,color=color)
 for ax,title in zip(axs,['Sensitivity: frozen-threshold recall','Sensitivity: realised false alarms']):ax.set_title(title);ax.set_ylim(bottom=0);ax.grid(alpha=.2);ax.legend()
 fig.tight_layout();savefig(fig,'sensitivity')
 # error explanations selected by fixed category rule, seed11 only
 q=p[(p.variant=='core')&(p.model=='ae')&(p.seed==11)&(p.rule=='primary05')&p.method.isin(['mean','top7'])]
 piv=q.pivot(index=['id','file','label'],columns='method',values='alert').reset_index().sort_values(['id','file'])
 categories={'Both missed (actual anomaly)':(piv.label==1)&(piv['mean']==0)&(piv.top7==0),'False alert on normal':(piv.label==0)&((piv['mean']==1)|(piv.top7==1)),'Rescued by top-seven':(piv.label==1)&(piv['mean']==0)&(piv.top7==1),'Lost by top-seven':(piv.label==1)&(piv['mean']==1)&(piv.top7==0),'Both detected anomaly':(piv.label==1)&(piv['mean']==1)&(piv.top7==1),'Both correct normal':(piv.label==0)&(piv['mean']==0)&(piv.top7==0)}
 examples=[];missing=[];(R/'audio_examples').mkdir(exist_ok=True)
 for cat,mask in categories.items():
  if not mask.any():missing.append(cat);continue
  r=piv[mask].iloc[0];id=r['id'];file=r.file;e=np.load(O/f'core_{id}_ae_11_errors.npz');ix=list(e['files']).index(file);err=e['test'][ix];top=np.argsort(err)[-7:];rate,w=wavfile.read(R/'data'/file);x=ex.pilot.load_clips([R/'data'/file])[0];seq=x.reshape(310,64).T
  label='anomaly' if r.label else 'normal';tag=f'{len(examples)+1:02d}_{id}_{Path(file).stem}';audio=f'audio_examples/{tag}.wav';shutil.copyfile(R/'data'/file,R/audio)
  fig,axs=plt.subplots(3,1,figsize=(10,6.3),sharex=True,gridspec_kw={'height_ratios':[1,1.5,1]})
  axs[0].plot(np.arange(len(w))[::16]/rate,w[::16]/32768,color='#34515c',lw=.5);axs[0].set_ylabel('Amplitude / full scale')
  axs[1].imshow(seq,origin='lower',aspect='auto',extent=[.016,9.936,0,64],cmap='magma');axs[1].set_ylabel('Mel band');axs[1].set_title('Log-Mel energy (same feature values)',fontsize=10)
  centers=np.arange(62)*.16+.096;axs[2].plot(centers,err,color=BLUE,lw=1);axs[2].scatter(centers[top],err[top],color=RED,s=23,label='Seven score contributions');axs[2].set_ylabel('Block MSE');axs[2].set_xlabel('Time (s)');axs[2].legend(fontsize=9)
  for ax in axs:
   for j in top:ax.axvspan(j*.16,j*.16+.192,color='#ea973e',alpha=.16)
   ax.set_xlim(0,10)
  fig.suptitle(f'{cat} | valve {id} | {Path(file).name} | official {label}',fontsize=12);fig.tight_layout();fig.canvas.draw()
  tight=fig.get_tightbbox(fig.canvas.get_renderer()); axis=axs[2].get_window_extent()
  timeline_left=100*(axis.x0/fig.dpi-tight.x0+.1)/(tight.width+.2);timeline_right=100*(axis.x1/fig.dpi-tight.x0+.1)/(tight.width+.2)
  savefig(fig,tag)
  rows=q[(q.id==id)&(q.file==file)].sort_values('method');vals={t.method:dict(score=float(t.score),threshold=float(t.threshold),alert=int(t.alert)) for t in rows.itertuples()}
  ar=audit[audit.file==file].iloc[0];j=int(err.argmax());note=f'Largest block error {err[j]:.3f} has input support {j*.16:.3f}-{j*.16+.192:.3f} s. RMS {ar.dbfs:.1f} dBFS; peak {ar.peak:.3f} of full scale. The panels show waveform amplitude, time-frequency energy and where reconstruction error rose. These are observed signal properties; the physical cause is unknown. Shading marks score contributions, not labelled fault intervals.'
  examples.append(dict(category=cat,id=id,file=file,label=int(r.label),audio=audio,figure=f'figures/{tag}.png',image=img(F/f'{tag}.png'),timeline_left_pct=timeline_left,timeline_right_pct=timeline_right,wav_sha256=hashlib.sha256((R/'data'/file).read_bytes()).hexdigest(),top7_indices=top.tolist(),errors=err.tolist(),values=vals,note=note))
 ex.savej(O/'examples.json',examples);ex.savej(O/'missing_example_categories.json',missing)
 def examplecard(e,embedded=True):
  vs=e['values'];desc='; '.join(f'{k}: score {v["score"]:.4f}, threshold {v["threshold"]:.4f} → {"ALERT" if v["alert"] else "quiet"}' for k,v in vs.items())
  return f'<article><h3>{html.escape(e["category"])}</h3><p><code>{html.escape(e["file"])}</code>; official label: {"anomaly" if e["label"] else "normal"}.</p><p>{desc}</p><img alt="Aligned waveform, log-Mel spectrogram and block errors" src="{e["image"] if embedded else e["figure"]}"><p>{e["note"]}</p><audio controls preload="metadata" src="{e["audio"]}"></audio></article>'
 # static readable start page
 display=means.rename(columns={'id':'Valve','method':'Scoring rule','recall':'Recall','fpr':'False-alarm rate','ap':'AP','auc':'ROC-AUC'})
 for c in ['Recall','False-alarm rate']:display[c]=display[c].map(lambda x:f'{x:.1%}')
 reversal=d.sort_values('delta_recall').iloc[0];rid=d.delta_recall.idxmin()
 challenge=f'The weakest valve is ID {rid}: mean paired recall change {100*reversal.delta_recall:+.1f} percentage points, false-alarm change {100*reversal.delta_fpr:+.1f} points. Even a positive macro result must survive this per-ID result.'
 start=f'''<p class="eyebrow">DEL AAT · verified local checkpoint · 29 November 2026</p><h1>Do seven high-error blocks make valve anomalies easier to catch?</h1><h2>Executive Summary</h2><p class="callout">{conclusion}</p><p>Four official valve IDs, each trained with its own normal recordings. ID00 is exploratory; historical exposure of IDs02/04/06 is unresolved. These are benchmark tests on noisy recordings, with no demonstrated plant applicability or noise-level robustness.</p><p><a href="listen.html">Play the recordings and follow the score →</a> · <a href="walkthrough.html">Learn the computation →</a></p><h2>One model, two ways to summarise errors</h2><p>A 10-second WAV becomes 311 STFT frames, of which 310 form 62 blocks of five frames. A 320→96→16→96→320 dense autoencoder reconstructs each standardised block. Mean scoring averages all 62 errors; top-seven averages the seven largest (11.3% of blocks). Both use the identical trained model and clips.</p><p>For each ID: first 200 sorted official training WAVs → 150 fit + 50 normal calibration (every fourth index). All official test clips are retained. Standardisation and model fit use fit clips only. The primary 5% target uses a conservative calibration order statistic, which here permits one strict exceedance in 50 (2%). It is a target under exchangeability, not a guaranteed test FPR.</p><img alt="Paired metrics for four valves" src="{img(F/'paired_metrics.png')}"><div class="scroll">{table(display)}</div><p>Each row is a three-seed mean, with equal weighting across IDs in macro summaries. Raw TP/FP/TN/FN for each run are in <a href="evidence.html#counts">the evidence tables</a>. Calibration FPR resolution is 1/50 = 2 percentage points; test normal resolution is 1/100 = 1 point. Seeds reuse the same clips and are not independent machines.</p><h2>A result that challenges the hypothesis</h2><p class="callout warning">{challenge}</p><h2>Ranking improvement does not set an operating threshold</h2><p>AP measures precision across the ranked list; the no-skill reference is each test set's anomaly prevalence (about 54%). Operating recall measures how many anomalies cross one frozen threshold. Better AP can coexist with almost no useful detection at a low false-alarm budget. The same calibration rule yields different score thresholds for the two methods. Normal test score distributions can shift differently, so equal calibration alert counts need not give equal test FPR.</p><img alt="Low-false-alarm ROC per ID with frozen threshold markers" src="{img(F/'low_fpr.png')}"><p>The curves and maximum recall at ≤5/100 false alerts are retrospective diagnostics. The markers use thresholds fixed using calibration normals; no test threshold is selected for deployment.</p><h2>Three real clips: inspect the failures too</h2>{''.join(examplecard(e) for e in examples[:3])}<p><a href="listen.html">All available categories, including losses and both-correct cases →</a></p><h2>What changes the decision next?</h2><p>Obtain repeat recordings of one accessible asset family with genuine session identifiers, operating state and independent engineer inspection. Freeze the recording/session-level split and threshold before opening outcomes. That test can distinguish useful acoustic detection from source dependence or operating-condition shortcuts.</p><h2>Read deeper</h2><p><a href="faculty_brief.html">Faculty discussion brief</a> · <a href="evidence.html">Data audit, PCA, ablations, provenance and requirements</a> · <a href="walkthrough.ipynb">Executed notebook</a> · <a href="README.md">Commands and reproducibility</a></p><p class="muted">Primary sources: <a href="https://zenodo.org/records/3678171">DCASE development dataset, release 1.0</a>; <a href="https://arxiv.org/abs/1909.09347">MIMII paper</a>; <a href="https://arxiv.org/abs/2006.05822">DCASE task paper</a>. Local evidence: results/all_metrics.csv and all_predictions.csv. Saved v1 metrics recompute exactly; full retraining recovered the ranking gain with 9 of 1,314 decisions changed. See the evidence page for deviations. No result here establishes a physical diagnosis, field validation, steam-trap applicability, publication novelty or savings.</p>'''
 (R/'START_HERE.html').write_text(page('DEL AAT — start here',start))
 # interactive timeline uses the same rendered x-axis for all three panels; no network/Python needed.
 jsdata=json.dumps(examples).replace('</','<\\/')
 listen='''<p class="eyebrow">Listen along · genuine benchmark audio</p><h1>Hear the recording. Inspect the decision.</h1><p>Choose a case. Play or seek: the red cursor follows the same time on the waveform, spectrogram and errors. Orange shading marks input support for top-seven score contributions. It is not a fault annotation.</p><label for="case">Example </label><select id="case"></select><article id="content"></article><p id="missing"></p><p>Selection: lexicographically first available ID/file in each predeclared decision category, seed 11, primary threshold. A missing category means none was found in these runs. The physical cause of a score spike is unknown.</p><p>Selected original WAV copies are included for local noncommercial education under the dataset's CC BY-NC-SA 4.0 terms; see <a href="AUDIO_LICENCE.html">attribution and licence</a>. If a WAV is missing, load its exact basename from your local <code>data/valve/test</code> copy. Static panels always remain visible.</p><script>const examples=__DATA__;const sel=document.getElementById('case');examples.forEach((e,i)=>sel.add(new Option(e.category+' · valve '+e.id,i)));function show(){const e=examples[+sel.value],v=e.values;document.getElementById('content').innerHTML=`<h2>${e.category}</h2><p><code>${e.file}</code>; official ${e.label?'anomaly':'normal'}</p><p>${Object.entries(v).map(([k,t])=>`${k}: score ${t.score.toFixed(4)}, threshold ${t.threshold.toFixed(4)} → ${t.alert?'ALERT':'quiet'}`).join('<br>')}</p><audio id="player" controls preload="metadata" src="${e.audio}"></audio><p><label>Load local WAV: <input id="wav" type="file" accept="audio/wav,.wav"></label></p><div class="timeline"><img id="panels" alt="Waveform, log-Mel energy and block MSE sharing seconds" src="${e.image}"><div id="cursor" class="cursor"></div></div><label>Timeline: <input id="seek" type="range" min="0" max="10" step=".01" value="0"></label> <output id="time">0.00 s</output><p>${e.note}</p><details><summary>Seven block contributions (zero-based indices)</summary><pre>${JSON.stringify(e.top7_indices)}</pre></details>`;const player=document.getElementById('player'),seek=document.getElementById('seek');function move(t){document.getElementById('cursor').style.left=(e.timeline_left_pct+(e.timeline_right_pct-e.timeline_left_pct)*t/10)+'%';seek.value=t;document.getElementById('time').textContent=t.toFixed(2)+' s'}player.ontimeupdate=()=>move(player.currentTime);seek.oninput=()=>{move(+seek.value);if(player.readyState)player.currentTime=+seek.value};document.getElementById('wav').onchange=async ev=>{const f=ev.target.files[0];if(f){const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await f.arrayBuffer()))).map(x=>x.toString(16).padStart(2,'0')).join('');if(digest!==e.wav_sha256){document.getElementById('time').textContent='WAV hash mismatch: this audio does not match these scores';return}player.src=URL.createObjectURL(f);document.getElementById('time').textContent=f.name+' verified and loaded'}};move(0)}sel.onchange=show;show();</script>'''.replace('__DATA__',jsdata)
 listen=listen.replace('<p id="missing"></p>',f'<p id="missing">Absent categories: {html.escape(", ".join(missing) or "none")}.</p>')
 (R/'listen.html').write_text(page('DEL listen-along',listen))
 # scientific evidence, all raw counts, sources, limitations
 counts=pd.read_csv(O/'data_counts.csv',dtype={'id':str});summary=json.loads((R/'evidence/audit_summary.json').read_text());dup=json.loads((R/'evidence/duplicate_checks.json').read_text());dl=json.loads((R/'evidence/download_verified.json').read_text());repro=json.loads((R/'evidence/pilot_retraining_comparison.json').read_text())
 raw=a[['id','seed','method','fit_n','cal_n','cal_alerts','tp','fp','tn','fn','recall','precision','fpr','ap','auc','prevalence']]
 primarypair=pairdf[(pairdf.variant=='core')&(pairdf.rule=='primary05')]
 pca=core[core.model=='pca'][['id','method','tp','fp','tn','fn','recall','fpr','ap','auc']]
 continuity=m[(m.variant=='core')&(m.model=='ae')&(m.rule=='pilot08')&m.method.isin(['mean','top7'])][['id','seed','method','cal_alerts','tp','fp','tn','fn','recall','fpr','ap','auc']]
 evid=f'''<h1>The evidence behind the DEL checkpoint</h1><p>{conclusion}</p><h2>Data audit: full valve archive</h2>{table(counts)}<p>One file equals one 10-second mono clip, not one independent session. Machine ID is available; genuine session, source recording, noise mix, operating condition and per-clip SNR are unavailable. The paper describes original recordings and mixed noise, but this release does not give a mapping to source groups. Filename numbers are clues only.</p><p>Audited {summary['n_files']} WAVs: 16 kHz, mono, 160,000 samples, signed 16-bit uncompressed PCM. Decode failures {summary['decode_failures']}; exclusions {summary['exclusions']}; silent clips {summary['silent_files']}; files with full-scale samples {summary['files_with_clipping']} ({summary['total_clipped_samples']} samples at |PCM|≥32767). Near-silence is reported as the fraction |PCM|≤1, not asserted to be acoustic silence. Unexpected files: {html.escape(str(summary['unexpected_files']))}.</p><p>Exact WAV and decoded-audio duplicate groups: {len(dup['exact_groups']['sha256'])}, {len(dup['exact_groups']['pcm_sha256'])}. Shared nonconstant aligned one-second hashes: {len(dup['shared_exact_1s_segments'])}; confirmed near-duplicate candidates: {len(dup['near_duplicate_pairs'])}. Candidate search: nearest aligned decimated waveform cosine ≥.98, then full decoded correlation ≥.995. This cannot rule out shifted clips, differently mixed source recordings, overlap at arbitrary offsets, or adjacent clips from one session. Hash disjointness is not independence.</p><p>All fit/cal/test manifests assert unique paths and WAV hashes. Official train/test boundaries are retained. Filename-block sensitivity places the first 150 training clips in fit and next 50 in calibration, versus interleaving every fourth clip. This tests sensitivity to filename order, not genuine session generalisation.</p><h2>Shortcuts we can test</h2><p>RMS loudness, zero crossings, near-silence fraction and filename sequence are tested as fixed increasing anomaly scores within each ID. Their ranking associations do not establish causes. Sequence scores can reflect different filename ranges by class rather than time; these are diagnosis-only checks, not deployment features. AUROC below .5 can also indicate an inverse association; no direction was chosen using labels. Header formats are uniform; machine identity is controlled by per-ID fitting, but cross-machine transfer is not tested. Factory noise identity, chronology, acquisition changes and source reuse cannot be fully tested without metadata.</p>{table(pd.read_csv(O/'shortcut_diagnostics.csv',dtype={'id':str}))}<h2 id="counts">Frozen primary operating points: every ID and seed</h2><p>50 normal calibration clips; conservative order statistic ceil(.95×51) = 49th smallest, strict > (one calibration alert unless ties). For exchangeable calibration and a new normal clip this uses normal ranks to target marginal ≤5% error; it does not give a high-confidence 5% guarantee for one deployment threshold. Dependence and distribution shift weaken that interpretation. The pilot's fifth-largest rule (four calibration alerts) is retained separately below.</p><div class="scroll">{table(raw)}</div><h2>Paired changes, top-seven minus mean</h2><div class="scroll">{table(primarypair)}</div><p>Variability over three seeds measures optimisation variability. Variability over four IDs describes four benchmark individuals, with potentially shared acquisition processes. Windows, seeds and repeated sensitivities add no independent machines or sessions. Genuine group metadata is missing: no group bootstrap or confidence interval is claimed. Reported means and ranges are descriptive.</p><h2>Macro means (equal weight per ID)</h2>{table(macro)}<h2>PCA rank 16: same features and information budget</h2><p>Full SVD, rank chosen to match the 16-dimensional latent width before reading additional local outcomes. StandardScaler fit on the same normal fit clips. PCA is deterministic; its one run is not duplicated across three artificial seeds. A gain for both models supports an aggregation effect, and does not establish a specifically neural advantage.</p>{table(pca)}<h2>One factor at a time</h2><p>Changing calibration assignment changes the macro AE recall comparison from 4.2%→5.3% to 3.6%→7.8%, while top-seven FPR rises from2.5% to4.6%. This partition sensitivity matters more than the core1.0-point recall gain. It does not validate either partition as independent sessions.</p><img alt="Calibration and budget sensitivity" src="{img(F/'sensitivity.png')}">{table(s)}<p>Core: 150 fit / 50 interleaved calibration. Block: same first-200 pool, 150 consecutive fit / 50 consecutive calibration. Budget75: first 75 core fit clips, same core 50 calibration. Both models and seeds 11/29/47 are retained (PCA once). Test clips are unchanged. These repeated evaluations are dependent and are not new validation.</p><h2>Predeclared aggregation ablation</h2>{table(ab)}<p>Fractions 5%,10%,20%,100% become k=4,7,13,62 after ceiling. This diagnoses the fixed aggregation rule; no winner is selected from test results. No added-noise or SNR experiment was run. Performance here is on noisy recordings, not evidence of robustness across noise levels.</p><details><summary>Pilot continuity rule: 4/50 calibration alerts</summary>{table(continuity)}</details><h2>Retrospective equal-FPR diagnostic</h2><p>Each metrics row records maximum test ROC recall at ≤5% FPR (with 100 test normals this is ≤5 false alerts). Thresholds from that sweep are never used as frozen operating thresholds. The stored standardized partial AUC uses sklearn roc_auc_score(max_fpr=.05), which is scaled so chance is .5; it is not the raw partial area.</p><h2>Reproduction and execution status</h2><pre>{html.escape(json.dumps(repro,indent=2))}</pre><p>Original v1 files remain at the parent directory; hashes are preserved in evidence/v1_hashes.json and checked at handover. Saved-score recomputation is distinct from full retraining. Numerical differences, if any, are explicitly recorded above. The standalone v1 script is copied unchanged to src/pilot_v1.py.</p><p>Full run settings: Hann STFT 1024, hop512, boundary=None, padded=False; unnormalised HTK-style triangular Mel filters; natural-log power floor 1e-10; five-frame nonoverlapping feature blocks (underlying STFT windows overlap); drop last one frame; 320 features. Fit-only StandardScaler. AE ReLU hidden layers96,16,96, linear output; 65,040 parameters; Adam LR .001, batch128, max_iter30, tol0, n_iter_no_change30, default alpha .0001, shuffle True; seeds11,29,47. Float32 features and model arrays; CPU and BLAS limited to one thread. Loss curves, actual iteration counts, warnings and measured times are stored per run. Reaching the fixed epoch cap is not established convergence. RSS is sampled after fit and is not a per-model peak memory measurement. Feature extraction/cache loading, fitting and inference times are separate.</p><h2>Provenance and licence</h2><p>Zenodo release1.0, 1 March2020, DOI10.5281/zenodo.3678171; dev_data_valve.zip, {dl['size']} bytes. Publisher MD5 {dl['published_md5']}; downloaded MD5 matches. Full archive SHA256 {dl['sha256']}. Every requested byte range was checked against Content-Range and byte length; chunks were SHA256 hashed; full assembled archive MD5 and all ZIP entry CRCs passed. All extracted WAV SHA256 and decoded PCM SHA256 are recorded. Only the valve archive was fetched.</p><p><a href="https://zenodo.org/records/3678171">[1] Primary release</a> · <a href="https://arxiv.org/abs/1909.09347">[2] MIMII paper</a> · <a href="https://arxiv.org/abs/2006.05822">[3] DCASE task paper</a>. Source snapshots and hashes: sources/source_manifest.json. Two papers' methods and results were read; their reported experiments were not reproduced. Detailed locators and bounded claims: <a href="sources/literature_notes.md">literature notes</a>. Dataset licence CC BY-NC-SA4.0; attribution on audio page. No original-paper figure is reused.</p><h2>AAT requirements and missing inputs</h2><p>The exact DEL topic/timeline PDFs, original pilot ZIP/walkthrough and requested industry brief were not found in the bounded local search. Therefore institutional completeness and review deadlines are unresolved. No date or mark allocation is invented.</p>{table(pd.read_csv(R/'evidence/requirements.csv'))}<p>Colab runtime execution remains unverified. The notebook was executed in a clean local Python kernel; its Colab smoke section is prepared and the exact platform gap is explicit. Do not present local execution as a Colab result.</p><h2>Reproduce or inspect</h2><p><a href="README.md">README: short and full paths</a> · <a href="evidence/EXPERIMENT_PLAN.md">Plan</a> · <a href="evidence/EXPOSURE_LIMITS.md">Exposure audit limits</a> · <a href="results/all_metrics.csv">All metrics</a> · <a href="results/all_predictions.csv">All predictions</a> · <a href="results/paired_changes.csv">Paired deltas</a> · <a href="evidence/verification.json">Verification receipt</a> · <a href="evidence/environment.json">Environment</a> · <a href="requirements-lock.txt">Dependency lock</a></p>'''
 retro=a.groupby(['id','method'])[['retrospective_recall_5FPR','recall','fpr']].mean().reset_index()
 retro.to_csv(O/'retrospective_id_summary.csv',index=False)
 retrohtml='<h2>Retrospective equal-FPR lookup (AE seed means)</h2><p>Maximum ranked test recall at ≤5% FPR, beside frozen operating recall/FPR. The diagnostic uses test labels and cannot choose a deployment threshold.</p>'+table(retro)
 evid=evid.replace('<h2>Reproduction and execution status</h2>',retrohtml+'<h2>Reproduction and execution status</h2>')
 (R/'evidence.html').write_text(page('DEL evidence and experiments',evid))
 faculty=f'''<p class="eyebrow">Faculty discussion · DEL AAT</p><h1>A defensible benchmark result, with a clear field test</h1><h2>30-second explanation</h2><p>We trained on normal valve sounds and compared averaging all reconstruction errors with averaging the seven largest. Across four benchmark valves, top-seven improved ranking, but frozen-threshold recall rose only from 4.2% to 5.3%; false alarms fell from 3.8% to 2.5%. ID06 lost recall. This is a useful scoring experiment, not a reliable factory alarm. The next test needs repeated sessions, operating context and independent engineer inspection.</p><h2>The fairest results to show</h2>{table(display)}<p>{challenge} Show operating recall and false alarms first, then AP. Put the PCA comparison and one actual miss and false alert beside the favourable examples. Four benchmark IDs and three repeated initialisations do not establish industrial generalisation.</p><h2>What could invalidate the interpretation?</h2><ul><li>Unrecorded prior outcome exposure or subsequent test-guided choices undermine confirmatory interpretation.</li><li>Shared source sessions, adjacent recordings or repeated noise mixes can make clip splits too optimistic; source mappings are unavailable.</li><li>Calibration shift can break the false-alert budget. Fifty normals give coarse tail estimates, and the pilot rule used an 8% calibration alert rate.</li><li>Loudness, recording order or acquisition differences may explain ranking. Shortcut diagnostics identify association, not a physical fault cause.</li><li>Gains shared by PCA point toward error aggregation; they do not by themselves justify a more complex neural model.</li></ul><h2>The first collaborator ask</h2><p>One accessible asset family; repeat measurements with operating context; an engineer who can independently verify condition; and permission to use the data. Obtain genuine session/source identifiers before splitting. Freeze a normal-only calibration protocol and a prospective operating point before examining independently assessed outcomes. Record quiet cases too, and log the review burden and missed conditions.</p><p>Minimum reusable observation fields for eventual CNS/SML/mini-project alignment: asset identity, timestamp, operating state, signal source, model/threshold version and independent inspection evidence. Keep this implementation scoped to DEL; reuse the exported fields and evidence later.</p><h2>SDG and claims</h2><p>SDG9 is the primary link: investigate maintainable industrial monitoring methods and evidence needed for reliable infrastructure. Publication, funding and steam-trap validation remain possibilities contingent on independent evidence and an appropriate collaborator. No savings, physical diagnosis, fault timing or field readiness is established.</p><h2>One experiment most likely to change the decision</h2><p>Repeat the frozen mean-versus-top-seven comparison on recordings split by genuine session and independently inspected condition, using a separate prospective normal calibration session. It addresses the main unresolved alternative: source/acquisition dependence rather than detectable condition change.</p><h2>Review preparation still needed</h2><p>Supply the exact DEL AAT topic and timeline PDFs to verify institutional requirements, dates and literature expectations. Run the supplied Colab smoke cell in an actual Colab runtime and save its execution receipt. These are open items, not inferred approvals.</p>'''
 (R/'faculty_brief.html').write_text(page('DEL faculty discussion brief',faculty))
 (R/'AUDIO_LICENCE.html').write_text(page('Audio attribution and licence','''<h1>Original audio attribution</h1><p>Selected unmodified WAV copies from DCASE2020 Challenge Task2 Development Dataset, release1.0, DOI <a href="https://doi.org/10.5281/zenodo.3678171">10.5281/zenodo.3678171</a>, created jointly by NTT Corporation and Hitachi, Ltd. Creators: Yuma Koizumi, Yohei Kawaguchi, Keisuke Imoto, Toshiki Nakamura, Yuki Nikaido, Ryo Tanabe, Harsh Purohit, Kaori Suefusa, Takashi Endo, Masahito Yasuda and Noboru Harada (publisher spelling).</p><p>Audio is licensed <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">Creative Commons Attribution-NonCommercial-ShareAlike4.0 International</a>. Use this local educational checkpoint noncommercially. No audio edits were made; example filenames are mapped to original archive paths in results/examples.json. Derived visualisations and example explanations are supplied under the same terms. No creator endorsement is implied.</p><p>Please cite the publisher-requested works: Koizumi et al., ToyADMOS, WASPAA2019; Purohit et al., MIMII Dataset, DCASE2019; Koizumi et al., Description and Discussion on DCASE2020 Challenge Task2, DCASE2020. Exact references and links are in the primary release record.</p>'''))
 record_settings()
 build_notebook(conclusion,examples)
 print(conclusion,flush=True)

def record_settings():
 settings={}
 for path in sorted((R/'models').glob('*.joblib')):
  bundle=joblib.load(path);model=bundle['model'];receipt=json.loads((O/(path.stem+'.json')).read_text())
  settings[path.stem]={'model_parameters':model.get_params(),'scaler_parameters':bundle['scaler'].get_params(),'learned_array_dtypes':sorted(set(str(a.dtype) for a in getattr(model,'coefs_', [getattr(model,'components_',np.array([]))]))),'runkey':bundle['runkey'],'timings_and_loss':receipt}
 ex.savej(R/'evidence/complete_settings.json',settings)
 before=pd.read_csv(R.parent/'results/metrics.csv');after=pd.read_csv(O/'pilot_rerun/metrics.csv')
 comparison=before.merge(after,on=['seed','method'],suffixes=('_v1','_rerun'))
 comparison.to_csv(O/'pilot_metrics_comparison.csv',index=False)
 ex.savej(R/'evidence/pilot_deviations.json',{'saved_metric_recomputation':'exact to 1e-12 tolerance','manifest':'exact match all419files','retraining':'9/1314 decisions differ; max abs clip score difference0.04990294575691223','cause':'unresolved: original detailed Python patch, hardware, BLAS configuration and training environment not archived in v1','implementation_deviations':'unchanged v1 code; same pinned NumPy/SciPy/sklearn; v2 primary threshold differs intentionally and pilot08 retained','original_vs_rerun':'results/pilot_metrics_comparison.csv'})

def build_notebook(conclusion,examples):
 n=nbformat.v4.new_notebook();cells=[]
 def md(s):cells.append(nbformat.v4.new_markdown_cell(s))
 def code(s):cells.append(nbformat.v4.new_code_cell(s))
 md('# DEL AAT: from a WAV to a defensible anomaly decision\n\n'+conclusion+'\n\nThis executed local walkthrough explains a fixed comparison, not a detector validated in a factory. ID00 is exploratory; earlier exposure of additional IDs is unresolved. **Read path:** populated outputs below. **Short run:** execute all cells from the v2 directory (uses cached data and saved models). **Full experiment:** `./run.sh full`. See START_HERE.html before the code.')
 md('## 1. Environment and evidence boundary\nOnly normal fit clips train the model. Separate normal calibration clips set thresholds. Official test labels are used for evaluation, never parameter fitting. All blocks remain in their parent clip split. CPU run; Colab execution is not verified.')
 code('''from pathlib import Path
import os, sys, json
os.environ['OPENBLAS_NUM_THREADS']='1'
ROOT = Path.cwd()
if not (ROOT/'results/all_metrics.csv').exists():
    raise FileNotFoundError('Run from the DEL v2 directory; see README.md')
sys.path.insert(0,str(ROOT/'src'))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from scipy.io import wavfile
from IPython.display import display, Image, Audio
import experiment as ex
print(sys.version)
print('Scope:',ROOT)
print('Feature/scoring dependencies:', np.__version__, ex.scipy.__version__, ex.sklearn.__version__)''')
 md('## 2. Worked numerical example before the recordings\nSuppose 55 blocks have error1 and seven have error10. Whole-clip averaging dilutes the seven large contributions. This is a synthetic arithmetic illustration, not a fault simulation.')
 code('''toy_errors = np.r_[np.ones(55), np.full(7,10.)]
mean_score = toy_errors.mean()
top7_score = np.partition(toy_errors,-7)[-7:].mean()
print(f'62 errors → whole-clip mean {mean_score:.6f}; top-seven {top7_score:.6f}')
fig,ax=plt.subplots(figsize=(9,2.8));ax.plot(toy_errors,'o-',markersize=3)
ax.set(xlabel='Block index (zero based)',ylabel='Squared error',title='Synthetic worked error vector');plt.show()''')
 md('## 3. A normal calibration set produces a threshold\nThe fixed primary rule is the ceil(.95×(n+1))th order statistic, clipped to the sample maximum. With n=50 that is the49th smallest; strict > gives one alert if scores are distinct. The pilot used the fifth-largest score, giving four alerts. Neither uses test anomalies.')
 code('''toy_calibration = np.arange(1,51)/10
index = min(len(toy_calibration)-1,int(np.ceil(.95*(len(toy_calibration)+1)))-1)
threshold = np.sort(toy_calibration)[index]
print('Primary threshold:',threshold,'calibration alerts:',int((toy_calibration>threshold).sum()),'/50')
print('Pilot threshold:',np.sort(toy_calibration)[-5],'alerts:',int((toy_calibration>np.sort(toy_calibration)[-5]).sum()),'/50')
print('Calibration alert count resolution = 2 percentage points; test normals = 1 point.')''')
 md('## 4. Read the actual data counts and split\nThese counts describe clips, not independent sessions. No genuine recording/session/SNR mapping is available. Filename-block splitting is a sensitivity proxy only.')
 code('''display(pd.read_csv(ROOT/'results/data_counts.csv',dtype={'id':str}))
split = pd.read_csv(ROOT/'results/split_core_00.csv',dtype={'id':str})
assert split.file.is_unique and split.sha256.is_unique
assert (split.loc[split.role!='test','label']==0).all()
display(split.groupby(['role','label']).size().rename('clips').reset_index())''')
 md('## 5. One genuine WAV becomes 62 blocks\nHann STFT1024 samples, hop512, no padding; 311 frames. Natural log of 64 triangular Mel-band powers; five consecutive frames form a320-dimensional block. Use310 frames for62 blocks; one final frame is dropped. Blocks do not share frames, but STFT windows overlap. Each block covers192ms of raw audio; block starts are160ms apart.')
 code('''example = json.loads((ROOT/'results/examples.json').read_text())[0]
wav_path = ROOT/'data'/example['file']
rate,signal = wavfile.read(wav_path)
blocks = ex.pilot.load_clips([wav_path])[0]
print('WAV:',example['file'])
print('Audio:',rate,'Hz;',signal.shape,signal.dtype)
print('Blocks:',blocks.shape,'→',blocks[0].shape,'for one block')
assert blocks.shape==(62,320)
fig,axes=plt.subplots(2,1,figsize=(9,4))
axes[0].plot(np.arange(len(signal))[::16]/rate,signal[::16]/32768,lw=.5)
axes[0].set(xlabel='Time (s)',ylabel='Amplitude / full scale')
axes[1].imshow(blocks.reshape(310,64).T,origin='lower',aspect='auto',extent=[.016,9.936,0,64],cmap='magma')
axes[1].set(xlabel='Time (s)',ylabel='Mel band');fig.tight_layout();plt.show()''')
 md('## 6. One320-vector goes through the autoencoder\nThe saved seed11 model was trained on150 normal fit clips, with fit-only scaling. The hidden layers compress320→96→16 and decode16→96→320. Final output is linear. No fault label enters this operation.')
 code('''bundle = joblib.load(ROOT/'models'/f"core_{example['id']}_ae_11.joblib")
model, scaler = bundle['model'], bundle['scaler']
standardised_block = scaler.transform(blocks[:1])
reconstruction = model.predict(standardised_block)
print('Input:',standardised_block.shape,'reconstruction:',reconstruction.shape)
print('Parameter count:',sum(a.size for a in model.coefs_+model.intercepts_))
print('First block MSE:',float(((reconstruction-standardised_block)**2).mean()))
fig,ax=plt.subplots(figsize=(9,2.8));ax.plot(standardised_block[0],label='Input',lw=1);ax.plot(reconstruction[0],label='Reconstructed',lw=1)
ax.set(xlabel='Feature dimension (five frames ×64 bands)',ylabel='Standardised value');ax.legend();plt.show()''')
 md('## 7. One error vector becomes two clip scores\nShaded/highlighted blocks are contributions to the score. They are not ground-truth fault timestamps or a physical diagnosis.')
 code('''error_vector, elapsed = ex.error(model,scaler,blocks[None])
error_vector = error_vector[0]
real_scores = {'mean':float(error_vector.mean()),'top7':float(np.partition(error_vector,-7)[-7:].mean())}
print('62 errors:',error_vector.shape,'scores:',real_scores)
for method,value in real_scores.items():
    np.testing.assert_allclose(value,example['values'][method]['score'],rtol=1e-6)
selected = np.argsort(error_vector)[-7:]
fig,ax=plt.subplots(figsize=(9,3));t=np.arange(62)*.16+.096;ax.plot(t,error_vector,label='Block MSE');ax.scatter(t[selected],error_vector[selected],color='#b84432',label='Top-seven contributions')
ax.set(xlabel='Block centre (s)',ylabel='Reconstruction MSE');ax.legend();plt.show()''')
 md('## 8. Real normal calibration, frozen decisions\nThe same order statistic is applied separately to each aggregation. Test normal scores can shift differently: identical calibration alert counts do not guarantee identical test false alarms.')
 code('''errors = np.load(ROOT/'results'/f"core_{example['id']}_ae_11_errors.npz")
calibration_errors = errors['cal']
for method,k in [('mean',62),('top7',7)]:
    calibration_scores = np.partition(calibration_errors,-k,axis=1)[:,-k:].mean(1)
    index=min(len(calibration_scores)-1,int(np.ceil(.95*(len(calibration_scores)+1)))-1)
    threshold=float(np.sort(calibration_scores)[index])
    assert np.isclose(threshold,example['values'][method]['threshold'])
    print(method,'threshold',round(threshold,6),'calibration alerts',int((calibration_scores>threshold).sum()),'/50', 'clip alert',real_scores[method]>threshold)
fig,ax=plt.subplots(figsize=(8,2.8));ax.plot(np.sort(calibration_scores),'o',markersize=3);ax.axhline(threshold,color='#b84432',label='Top-seven threshold');ax.set(xlabel='Normal calibration order',ylabel='Top-seven score');ax.legend();plt.show()''')
 md('## 9. Genuine failures and contrasting decisions\nPlay the selected recordings in the local HTML viewer for a moving shared timeline. This notebook embeds figures and audio outputs. Audio is unmodified CC BY-NC-SA4.0 data; see AUDIO_LICENCE.html.')
 code('''examples=json.loads((ROOT/'results/examples.json').read_text())
for item in examples[:3]:
    print(item['category'],item['file'],item['values'])
    display(Image(filename=str(ROOT/item['figure'])))
    display(Audio(filename=str(ROOT/item['audio'])))
    print(item['note'])''')
 md('## 10. All IDs, imbalance-aware metrics and the comparator\nAP depends on prevalence. These official tests are about54% anomalous; that is not a plausible factory fault base rate. Recall, precision and false-alarm rates are reported with TP/FP/TN/FN. Seed variability is not session or machine uncertainty.')
 code('''metrics=pd.read_csv(ROOT/'results/all_metrics.csv',dtype={'id':str})
core=metrics.query("variant=='core' and rule=='primary05' and method in ['mean','top7']")
display(core[['id','model','seed','method','tp','fp','tn','fn','recall','precision','fpr','ap','auc','prevalence']])
display(pd.read_csv(ROOT/'results/macro_core.csv'))
display(Image(filename=str(ROOT/'figures/low_fpr.png')))
print('ROC curves and equal-FPR sweep are retrospective; markers are frozen-calibration operating points.')''')
 md('## 11. Controlled sensitivity and parameter ablation\nThese choices were fixed before additional local outcomes. Change one factor at a time; do not choose a test-set winner. PCA rank16 matches the latent width and was not label tuned. Repeated sensitivities reuse the test clips.')
 code('''display(pd.read_csv(ROOT/'results/sensitivity_summary.csv'))
display(pd.read_csv(ROOT/'results/aggregation_ablation.csv'))
display(Image(filename=str(ROOT/'figures/sensitivity.png')))
print('No controlled noise-level experiment or field validation was run.')''')
 md('## 12. Short smoke test / Colab preparation\nThe following small CPU fit confirms the dense input/output path; it does not reproduce the full experiment. It was run locally in a clean kernel. **Actual Colab execution is unverified.** In Colab: upload the v2 checkpoint or mount your own Drive copy, `%cd` to it, run `%pip install -r requirements-lock.txt` (platform-specific packages may require using the shorter requirements-core.txt), then execute this cell and the WAV transformation cells. Save runtime/Python/package versions and output. Use the provided file SHA256 manifests to check the WAVs. GPU is not used by sklearn MLPRegressor.')
 code('''from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
normal_file = split.loc[split.role=='fit','file'].iloc[0]
smoke_blocks = ex.pilot.load_clips([ROOT/'data'/normal_file])[0]
smoke_scaler = StandardScaler().fit(smoke_blocks)
smoke_x = smoke_scaler.transform(smoke_blocks)
with threadpool_limits(limits=1):
    smoke_model = MLPRegressor(hidden_layer_sizes=(96,16,96),max_iter=2,batch_size=32,random_state=11,tol=0,n_iter_no_change=2).fit(smoke_x,smoke_x)
assert smoke_model.predict(smoke_x[:1]).shape==(1,320)
print('CPU smoke passed; no Colab-runtime or GPU claim.')''')
 md('## 13. Full experiment path and limits\nFrom a terminal in this directory:\n```sh\n./run.sh setup      # Python3.12 + pinned dependencies\n./run.sh full       # verified download → audit → unchanged pilot → all planned runs → outputs → checks\n./run.sh serve      # open http://127.0.0.1:8765/START_HERE.html\n```\nModels and feature caches are keyed by code, WAV hashes and split manifests; interruption can resume without treating stale split fits as current. Full archive checksum and ZIP CRC verification are required. Thresholds use normal calibration only. Every run has settings, loss curves, measured fit and inference times; feature/cache timing is separate. See evidence.html for all results and outstanding inputs. The most useful next experiment is a genuine-session split with independent engineer condition evidence, not a larger model suite.')
 n.cells=cells;n.metadata={'kernelspec':{'display_name':'DEL v2 (Python 3.12)','language':'python','name':'del-v2'},'language_info':{'name':'python','version':'3.12'}}
 target=R/'walkthrough.ipynb';nbformat.write(n,target)
 subprocess.run([sys.executable,'-m','ipykernel','install','--prefix',str(R/'runtime'),'--name','del-v2','--display-name','DEL v2 (Python 3.12)'],check=True,capture_output=True)
 os.environ['JUPYTER_PATH']=str(R/'runtime/share/jupyter')
 t=time.perf_counter();NotebookClient(n,timeout=180,kernel_name='del-v2',resources={'metadata':{'path':str(R)}}).execute();nbformat.write(n,target)
 exporter=HTMLExporter();exporter.exclude_input_prompt=True;exporter.exclude_output_prompt=True
 body,_=exporter.from_notebook_node(n);body=body.replace('<title>Notebook</title>','<title>DEL AAT walkthrough</title>');(R/'walkthrough.html').write_text(body)
 ex.savej(R/'evidence/notebook_execution.json',dict(clean_kernel=True,kernel='del-v2',python=sys.version,executed_cells=sum(c.cell_type=='code' for c in n.cells),seconds=time.perf_counter()-t,colab_runtime_verified=False,errors=[o for c in n.cells if c.cell_type=='code' for o in c.outputs if o.output_type=='error']))
if __name__=='__main__':build()
