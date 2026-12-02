"""Render a portable, self-contained report from the verified CSV outputs."""
import base64
import csv
import html
import io
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

base=Path(__file__).resolve().parent
def read(name):
    with (base/name).open() as f:
        return list(csv.DictReader(f))
rows=read('results/metrics.csv')
audio=read('results/audio_audit.csv')
preds=read('results/predictions.csv')
def select(plan, model, valve, method):
    return [r for r in rows if (r['plan'],r['model'],r['valve'],r['method'])==(plan,model,valve,method)]
def avg(group,k):
    return mean(float(r[k]) for r in group)
def table(head,body):
    line=lambda row,tag:'<tr>'+''.join(f'<{tag}>{html.escape(str(v))}</{tag}>' for v in row)+'</tr>'
    return '<div class="table"><table><thead>'+line(head,'th')+'</thead><tbody>'+''.join(line(r,'td') for r in body)+'</tbody></table></div>'
def primary(model,plan,valves):
    body=[]
    for valve in valves:
        groups=[select(plan,model,valve,m) for m in ('mean','top7')]
        if not all(groups): continue
        paired=lambda k,d:' → '.join(format(avg(g,k),d) for g in groups)
        body.append([valve,paired('ap','.3f'),paired('recall','.1%'),paired('fpr','.1%'),paired('recall_at_5pct','.1%')])
    return table(['Valve','Average precision','Frozen recall','Frozen false alarm rate','Recall at 5% cap¹'],body)
valves=('02','04','06')
def macro(k,m):
    return mean(avg(select('original','AE',v,m),k) for v in valves)
consistent=all(avg(select('original','AE',v,'top7'),'recall')>avg(select('original','AE',v,'mean'),'recall') and avg(select('original','AE',v,'top7'),'fpr')<=avg(select('original','AE',v,'mean'),'fpr') for v in valves)
headline='The top-seven rule met the preset consistency criterion' if consistent else 'The top-seven rule did not meet the preset consistency criterion'
fig, axes=plt.subplots(1,3,figsize=(9,3.05),sharey=True,layout='constrained')
for ax,valve in zip(axes,valves):
    for method,color,label in [('mean','#865b47','Whole mean'),('top7','#365e4e','Top seven')]:
        part=[r for r in preds if (r['valve'],r['plan'],r['model'],r['seed'],r['method'])==(valve,'original','AE','11',method)]
        x,y,_=roc_curve([int(r['label']) for r in part],[float(r['score']) for r in part])
        ax.step(x*100,y*100,where='post',color=color,label=label)
    ax.axvline(5,color='#8b8b8b',linestyle=':')
    ax.set(title=f'Valve {valve}',xlim=(0,20),ylim=(0,100),xlabel='False alarm rate (%)')
    ax.grid(alpha=.18)
axes[0].set_ylabel('Recall (%)')
axes[-1].legend(loc='upper left',fontsize=8,frameon=False)
buf=io.BytesIO()
fig.savefig(buf,format='png',dpi=170)
plt.close(fig)
b64=lambda b:base64.b64encode(b).decode()
audit=[]
for v in ('00',*valves):
    data=[r for r in audio if r['partition']=='test' and r['valve']==v]
    train=[r for r in audio if r['partition']=='train' and r['valve']==v]
    labels=[r['label']=='anomaly' for r in data]
    audit.append([v,len(train),len(data)-sum(labels),sum(labels),
                  sum(int(r['clipped'])>0 for r in train+data),f"{roc_auc_score(labels,[float(r['rms']) for r in data]):.3f}"])
examples=''
for r in read('results/cases.csv'):
    img=base/'results'/Path(r['file']).with_suffix('.png')
    examples+=f"""<details><summary>{r['description']} · {r['file']}</summary>
<p>Whole mean {float(r['baseline']):.3f} against {float(r['mean_threshold']):.3f}. Top seven {float(r['alternative']):.3f} against {float(r['top_threshold']):.3f}.</p>
<img alt="Waveform, feature map and block errors" src="data:image/png;base64,{b64(img.read_bytes())}">
<p><label>Load the matching WAV <input type="file" accept=".wav,audio/wav" data-name="{r['file']}"></label></p><audio controls></audio><output></output></details>"""
doc=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>DEL Valve Study · Start Here</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f5f3eb;color:#28332b;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:950px;margin:auto;padding:32px 20px 60px}}h1,h2{{font-family:Georgia,serif;line-height:1.15}}h1{{font-size:clamp(2rem,5vw,3.4rem);margin:.2em 0}}h2{{font-size:1.65rem;margin-top:1.7em}}.eyebrow{{color:#365e4e;font-weight:700;letter-spacing:.09em;font-size:.8rem}}.lead,details{{background:#e8eee5;padding:15px 18px;border-radius:8px}}.table{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;background:#fffaf2;font-size:.93em}}td,th{{text-align:left;padding:9px;border-bottom:1px solid #d3dbd2;white-space:nowrap}}th{{background:#dce8db}}img{{width:100%;height:auto;display:block;margin:12px 0}}details{{margin:10px 0}}summary{{cursor:pointer;font-weight:650}}a{{color:#295548}}small{{display:block;margin-top:7px}}
</style><main>
<div class="eyebrow">DEEP LEARNING AAT · FOLLOW-UP EXPERIMENT</div><h1>{headline}</h1>
<p class="lead">Across follow-up valves 02, 04 and 06, mean average precision was <b>{macro('ap','mean'):.3f} → {macro('ap','top7'):.3f}</b>.
With frozen thresholds, mean recall was <b>{macro('recall','mean'):.1%} → {macro('recall','top7'):.1%}</b> and the realised false alarm rate was <b>{macro('fpr','mean'):.1%} → {macro('fpr','top7'):.1%}</b>.
Averaging the three IDs gives each valve equal weight.</p>
<h2>What we tested</h2><p>150 normal recordings fit a reconstruction model for each valve. Another 50 normal clips set each alert threshold. For a test clip, we compared the mean of all 62 block errors against the mean of its seven highest errors. Both scores came from the same fitted model. ID 00 was previously explored. The other IDs repeat the method with their own normal references.</p>
{primary('AE','original',('00',*valves))}
<small>¹ A retrospective threshold sweep. The neural trials use seeds 11, 29 and 47 and the tables average their metrics. Each frozen threshold flags at most four of 50 calibration clips. The alert rates can change on fresh clips.</small>
<img alt="Low false alarm ROC curves for valves 02, 04 and 06" src="data:image/png;base64,{b64(buf.getvalue())}">
<small>Shown for seed 11. The dotted line shows the 5% test false alarm cap. The table averages the three seeds.</small>
<h2>Could a simpler model explain the result?</h2>
<p>PCA reconstructs the same inputs with a linear 16-component bottleneck. These rows show whether changing the clip score also matters without a neural model.</p>
{primary('PCA','original',('00',*valves))}
<h2>How did the training and calibration split affect it?</h2>
<p>Using the last 50 sorted training filenames for calibration and the first 150 for fitting changes both subsets while preserving their sizes. Filename order is a sensitivity check. Actual recording sessions remain unknown.</p>
{primary('AE','contiguous',valves)}
<h2>What was checked in the recordings?</h2>
{table(['Valve','Normal training pool used','Test normal','Test anomaly','Clips with any full-scale sample','RMS-only test ROC-AUC'],audit)}
<p>All 1,679 extracted clips decoded as 10-second mono 16 kHz PCM. There were zero duplicate decoded-audio hashes. The official archive lists 3,291 normal train clips; we used 800. Each RMS-only AUC uses the raw root-mean-square amplitude as the score, with higher values ranked more anomalous. ID 00 separates almost perfectly in the reverse direction and ID 02 separates strongly in the stated direction. This flags a possible recording shortcut. It cannot determine what the model used. Recording sessions, shared original sources, near-duplicates and controlled SNR were not resolved. The entire ZIP checksum was not verified because the study retrieved selected byte ranges.</p>
<h2>Walk through three real decisions</h2>
<p>These are matched cases from the reproduced ID 00 run. Orange bars are the seven block errors used in the alternative score. They indicate what the model scored highly. Clip-level labels cannot locate the physical fault. The figures work offline; load the named local WAV to listen. The audio is not bundled.</p>
{examples}
<h2>What to take to Ma’am</h2>
<p>“We reproduced the one-valve pilot, extended it to three further valve IDs, and compared the scoring change with PCA. The per-valve results and the false alarm rates matter more than the headline average. For a field pilot we want recordings paired with engineer-verified inspection outcomes from one equipment family.”</p>
<p>Benchmark source <a href="https://doi.org/10.5281/zenodo.3678171">DCASE 2020 development archive</a>. See the protocol and results files for replay instructions, parameters, split manifests and confusion counts.</p>
</main><script>
document.querySelectorAll('input[data-name]').forEach(input=>input.addEventListener('change',()=>{{
const player=input.closest('details').querySelector('audio'), out=input.closest('details').querySelector('output');
const file=input.files[0]; if(!file)return;
if(player.dataset.url)URL.revokeObjectURL(player.dataset.url);
if(file.name!==input.dataset.name){{player.removeAttribute('src');player.load();out.textContent='Select '+input.dataset.name;return;}}
player.dataset.url=URL.createObjectURL(file);player.src=player.dataset.url;
out.textContent=' Loaded '+file.name;
}}));
</script></html>"""
(base/'START-HERE.html').write_text(doc)
print(headline)
for key in ('ap','recall','fpr','recall_at_5pct'):
    print(key,macro(key,'mean'),macro(key,'top7'))
print('audit',audit)
