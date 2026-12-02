"""Resumable full valve-only archive download, verified byte ranges + publisher MD5."""
from pathlib import Path
import concurrent.futures,requests,hashlib,json,time,zipfile,os
R=Path(__file__).resolve().parents[1]; D=R/'data';D.mkdir(exist_ok=True)
URL='https://zenodo.org/records/3678171/files/dev_data_valve.zip?download=1'
SIZE=1013925627; STEP=32*1024*1024; MD5='34d2672f55bb041589ef79c10dc89934'
parts=D/'ranges';parts.mkdir(exist_ok=True)
def part(start):
 end=min(start+STEP,SIZE)-1;p=parts/f'{start}-{end}.bin';j=p.with_suffix('.json')
 if p.exists() and j.exists():
  meta=json.loads(j.read_text())
  if p.stat().st_size==end-start+1 and hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha256']:return meta
 for attempt in range(5):
  try:
   with requests.get(URL,headers={'Range':f'bytes={start}-{end}'},timeout=(30,120),stream=True) as r:
    assert r.status_code==206,(r.status_code,start)
    assert r.headers['Content-Range']==f'bytes {start}-{end}/{SIZE}',dict(r.headers)
    tmp=p.with_suffix('.partial')
    with tmp.open('wb') as f:
     for b in r.iter_content(1024*1024):f.write(b)
    assert tmp.stat().st_size==end-start+1
    os.replace(tmp,p)
    meta={'start':start,'end':end,'status':206,'content_range':r.headers['Content-Range'],'sha256':hashlib.sha256(p.read_bytes()).hexdigest()};j.write_text(json.dumps(meta));print('verified range',start,end,flush=True);return meta
  except Exception as e:
   print('retry',start,str(e),flush=True);time.sleep(5*(attempt+1))
 raise RuntimeError(start)
archive=D/'dev_data_valve_verified.zip'
if not archive.exists():
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool: metadata=list(pool.map(part,range(0,SIZE,STEP)))
 with archive.with_suffix('.partial').open('wb') as f:
  for m in metadata:
   with (parts/f"{m['start']}-{m['end']}.bin").open('rb') as p:
    while b:=p.read(1024*1024):f.write(b)
 os.replace(archive.with_suffix('.partial'),archive)
h=hashlib.md5();sh=hashlib.sha256()
with archive.open('rb') as f:
 while b:=f.read(1024*1024):h.update(b);sh.update(b)
assert h.hexdigest()==MD5,h.hexdigest()
with zipfile.ZipFile(archive) as z:
 bad=z.testzip();assert bad is None,bad
 entries=[{'file':x.filename,'crc32':f'{x.CRC:08x}','bytes':x.file_size,'compressed':x.compress_size} for x in z.infolist()]
 for x in z.infolist():
  target=(D/x.filename).resolve();assert target.is_relative_to(D.resolve())
 z.extractall(D)
(R/'evidence/archive_entries.json').write_text(json.dumps(entries,indent=2))
(R/'evidence/download_verified.json').write_text(json.dumps({'url':URL,'release':'1.0, March 1 2020','doi':'10.5281/zenodo.3678171','licence':'CC BY-NC-SA 4.0','size':SIZE,'published_md5':MD5,'actual_md5':h.hexdigest(),'sha256':sh.hexdigest(),'full_archive_checksum_verified':True,'all_entry_CRC_verified':True,'range_metadata':'data/ranges/*.json','retrieved_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2))
print('FULL ARCHIVE VERIFIED AND EXTRACTED',len(entries),flush=True)
