"""Offline file:// browser QA on the Mac; no server and no downloads."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

R=Path(__file__).resolve().parent

def main():
    (R/'qa').mkdir(exist_ok=True)
    errors=[];network=[];checks=[]
    with sync_playwright() as pw:
        # Use installed Chrome, preserving the user's normal browser profile.
        browser=pw.chromium.launch(channel='chrome',headless=True)
        context=browser.new_context(viewport={'width':1440,'height':1050},device_scale_factor=1,offline=True)
        page=context.new_page()
        page.on('pageerror',lambda error: errors.append(str(error)))
        page.on('request',lambda request: network.append(request.url) if request.url.startswith(('http:','https:')) else None)
        page.goto((R/'START-HERE.html').as_uri(),wait_until='load')
        assert page.title()=='DEL Valve AAT · Recording-gain audit'
        assert page.locator('img').evaluate_all('(imgs)=>imgs.every(i=>i.complete&&i.naturalWidth>0)')
        assert page.locator('#valves tbody tr').count()==16
        assert page.locator('#reproduction > .table-wrap tbody tr').count()==7
        import pandas as pd
        per=pd.read_csv(R/'per_valve.csv',dtype={'valve':str})
        for pipeline in ['raw','rms005']:
            for model in ['ae','pca']:
                for method in ['mean','top7']:
                    page.select_option('#pipeline',pipeline);page.select_option('#model',model);page.select_option('#method',method)
                    rows=page.locator('#operating-table tbody tr')
                    assert rows.count()==4
                    for i,valve in enumerate(['00','02','04','06']):
                        cells=rows.nth(i).locator('td').all_text_contents()
                        assert cells[:2]==[valve,'100']
                        for j,gain in enumerate([-6,0,6]):
                            row=per[(per.valve==valve)&(per.pipeline==pipeline)&(per.model==model)&(per.method==method)&(per.gain_db==gain)].iloc[0]
                            expected=f'{100*row.fpr:.2f}% / {100*row.recall:.2f}%'
                            assert cells[j+2]==expected,(pipeline,model,method,valve,gain,cells[j+2],expected)
                    checks.append(dict(pipeline=pipeline,model=model,method=method,valves_checked=4))
        page.click('#reset')
        assert page.input_value('#pipeline')=='raw' and page.input_value('#model')=='ae' and page.input_value('#method')=='top7'
        page.locator('#frozen-thresholds summary').click()
        assert page.locator('#frozen-thresholds tbody tr').count()==64
        for identity,filename in [('per-valve-gain-table','per_valve_gain_table.csv'),('per-valve-fpr-table','per_valve_false_alarm_table.csv')]:
            page.locator('#'+identity).locator('xpath=ancestor::details/summary').click()
            source=pd.read_csv(R/filename,dtype={'valve':str})
            displayed=page.locator('#'+identity+' tbody tr')
            assert displayed.count()==len(source)==32
            for i,r in enumerate(source.itertuples()):
                cells=displayed.nth(i).locator('td').all_text_contents()
                assert cells[:4]==[r.valve,'Raw' if r.pipeline=='raw' else 'RMS 0.05',r.model.upper(),r.method]
                for j,suffix in enumerate(['minus6','original','plus6']):
                    if identity=='per-valve-gain-table':expected=f'{getattr(r,"ap_"+suffix):.4f}'
                    else:
                        fp=getattr(r,'fp_'+suffix);n=getattr(r,'normal_decisions_'+suffix);fpr=getattr(r,'fpr_'+suffix)
                        expected=f'{fp}/{n} ({100*fpr:.2f}%)'
                    assert cells[j+4]==expected,(identity,i,j,cells[j+4],expected)
        page.locator('#reproduction details summary').click()
        assert page.locator('#reproduction details tbody tr').count()==18
        # Every local evidence link resolves without fetching anything remotely.
        links=page.locator('a[href]').evaluate_all('(a)=>a.map(x=>x.getAttribute("href"))')
        for href in links:
            if not href.startswith(('#','https:','http:')) and href!='browser_qa.json':
                assert (R/href).is_file(),href
        screenshots=[]
        for name,width,height in [('desktop',1440,1050),('narrow',390,844)]:
            page.set_viewport_size({'width':width,'height':height})
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),name
            page.screenshot(path=str(R/'qa'/f'{name}-full.png'),full_page=True)
            screenshots.append(f'qa/{name}-full.png')
            for section in ['summary','gain','valves','reproduction','methods']:
                page.locator('#'+section).screenshot(path=str(R/'qa'/f'{name}-{section}.png'))
                screenshots.append(f'qa/{name}-{section}.png')
        assert not errors,errors
        assert not network,network
        result=dict(status='PASS',browser=browser.version,application='Installed Google Chrome, headless on macOS',
                    delivery='file://, offline=True, no HTTP server',network_requests=network,uncaught_errors=errors,
                    controls_checked=checks,reset_verified=True,threshold_rows=64,reproduction_checks=7,
                    per_valve_ap_gain_rows=32,per_valve_false_alarm_count_rows=32,
                    original_gain_per_valve_rows=16,all_local_evidence_links_exist=True,
                    responsive_widths=[1440,390],screenshots=screenshots,
                    visual_inspection='Screenshots saved; human/agent visual inspection recorded separately.')
        context.close();browser.close()
    (R/'browser_qa.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
