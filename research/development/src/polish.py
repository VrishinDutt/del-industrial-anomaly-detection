from pathlib import Path
p=Path(__file__).parent/'build_deliverables.py';s=p.read_text()
s=s.replace("fig.suptitle(f'{cat} | valve {id} | {Path(file).name} | official {label}',fontsize=12);fig.tight_layout();savefig(fig,tag)","fig.suptitle(f'{cat} | valve {id} | {Path(file).name} | official {label}',fontsize=12);fig.tight_layout();fig.canvas.draw()\n  tight=fig.get_tightbbox(fig.canvas.get_renderer()); axis=axs[2].get_window_extent()\n  timeline_left=100*(axis.x0/fig.dpi-tight.x0+.1)/(tight.width+.2);timeline_right=100*(axis.x1/fig.dpi-tight.x0+.1)/(tight.width+.2)\n  savefig(fig,tag)")
s=s.replace("top7_indices=top.tolist(),errors=err.tolist()","timeline_left_pct=timeline_left,timeline_right_pct=timeline_right,wav_sha256=hashlib.sha256((R/'data'/file).read_bytes()).hexdigest(),top7_indices=top.tolist(),errors=err.tolist()")
s=s.replace("(9.3+89.2*t/10)+'%'","(e.timeline_left_pct+(e.timeline_right_pct-e.timeline_left_pct)*t/10)+'%'")
s=s.replace("document.getElementById('wav').onchange=e=>{const f=e.target.files[0];if(f){player.src=URL.createObjectURL(f);document.getElementById('time').textContent=f.name+' loaded'}}","document.getElementById('wav').onchange=async ev=>{const f=ev.target.files[0];if(f){const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await f.arrayBuffer()))).map(x=>x.toString(16).padStart(2,'0')).join('');if(digest!==e.wav_sha256){document.getElementById('time').textContent='WAV hash mismatch: this audio does not match these scores';return}player.src=URL.createObjectURL(f);document.getElementById('time').textContent=f.name+' verified and loaded'}}")
s=s.replace("mean paired recall change {reversal.delta_recall:+.1%}, false-alarm change {reversal.delta_fpr:+.1%}","mean paired recall change {100*reversal.delta_recall:+.1f} percentage points, false-alarm change {100*reversal.delta_fpr:+.1f} points")
s=s.replace("No result here establishes a physical diagnosis", "Saved v1 metrics recompute exactly; full retraining recovered the ranking gain with 9 of 1,314 decisions changed. See the evidence page for deviations. No result here establishes a physical diagnosis")
s=s.replace("<h2>One factor at a time</h2>","<h2>One factor at a time</h2><p>Changing calibration assignment changes the macro AE recall comparison from 4.2%→5.3% to 3.6%→7.8%, while top-seven FPR rises from2.5% to4.6%. This partition sensitivity matters more than the core1.0-point recall gain. It does not validate either partition as independent sessions.</p>")
s=s.replace("Source/noise matching, precise fault times", "Source/noise matching, precise fault times")
s=s.replace("Their ranking associations do not establish causes.","Their ranking associations do not establish causes. Sequence scores can reflect different filename ranges by class rather than time; these are diagnosis-only checks, not deployment features. AUROC below .5 can also indicate an inverse association; no direction was chosen using labels.")
s=s.replace("build_notebook(conclusion,examples)","record_settings()\n build_notebook(conclusion,examples)",1)
# Add complete frozen model settings without refitting.
s=s.replace("def build_notebook(conclusion,examples):",'''def record_settings():
 settings={}
 for path in sorted((R/'models').glob('*.joblib')):
  bundle=joblib.load(path);model=bundle['model'];receipt=json.loads((O/(path.stem+'.json')).read_text())
  settings[path.stem]={'model_parameters':model.get_params(),'scaler_parameters':bundle['scaler'].get_params(),'learned_array_dtypes':sorted(set(str(a.dtype) for a in getattr(model,'coefs_', [getattr(model,'components_',np.array([]))]))),'runkey':bundle['runkey'],'timings_and_loss':receipt}
 ex.savej(R/'evidence/complete_settings.json',settings)
 before=pd.read_csv(R.parent/'results/metrics.csv');after=pd.read_csv(O/'pilot_rerun/metrics.csv')
 comparison=before.merge(after,on=['seed','method'],suffixes=('_v1','_rerun'))
 comparison.to_csv(O/'pilot_metrics_comparison.csv',index=False)
 ex.savej(R/'evidence/pilot_deviations.json',{'saved_metric_recomputation':'exact to 1e-12 tolerance','manifest':'exact match all419files','retraining':'9/1314 decisions differ; max abs clip score difference0.04990294575691223','cause':'unresolved: original detailed Python patch, hardware, BLAS configuration and training environment not archived in v1','implementation_deviations':'unchanged v1 code; same pinned NumPy/SciPy/sklearn; v2 primary threshold differs intentionally and pilot08 retained','original_vs_rerun':'results/pilot_metrics_comparison.csv'})

def build_notebook(conclusion,examples):''')
# title and student readability spacing
s=s.replace("body,_=exporter.from_notebook_node(n);(R/'walkthrough.html').write_text(body)","body,_=exporter.from_notebook_node(n);body=body.replace('<title>Notebook</title>','<title>DEL AAT walkthrough</title>');(R/'walkthrough.html').write_text(body)")
s=s.replace("smoke_scaler = StandardScaler().fit(smoke_blocks)","smoke_scaler = StandardScaler().fit(smoke_blocks)")
p.write_text(s)
