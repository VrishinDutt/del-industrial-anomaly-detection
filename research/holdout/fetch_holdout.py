import concurrent.futures as cf
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ARCHIVES = ((3727685, 'train', 615645426),(3841772,'test',227910009))

def fetch(root, record, split, size):
    filename=f'eval_data_{split}_valve.zip'
    url=f'https://zenodo.org/records/{record}/files/{filename}?download=1'
    def get(a,b):
        path=root/f'{record}-{a}-{b}'
        if path.is_file() and path.stat().st_size==b-a+1:
            return path
        part=path.with_suffix('.partial')
        head=path.with_suffix('.head')
        subprocess.run(['curl','-fsSL','--retry','2','--max-time','90','--range',f'{a}-{b}',
            '-D',str(head),'-o',str(part),url+f'&holdout={a}-{b}'],check=True)
        if f'content-range: bytes {a}-{b}/{size}' not in head.read_text().lower() or part.stat().st_size != b-a+1:
            raise ValueError(f'Unexpected range {a}-{b}')
        part.replace(path)
        return path
    first=size-750000
    tail=root/f'{record}.tail'
    if not tail.is_file() or tail.stat().st_size!=750000:
        tail=get(first,size-1)
    sparse=root/f'{record}.sparse'
    with sparse.open('wb') as f:
        f.seek(first)
        f.write(tail.read_bytes())
    with zipfile.ZipFile(sparse) as z:
        index=sorted(z.infolist(),key=lambda x:x.header_offset)
    offsets={x.header_offset:y.header_offset-1 for x,y in zip(index,index[1:])}
    if index[-1].filename.endswith('.wav'):
        last_member=index[-1]
        offsets[last_member.header_offset]=last_member.header_offset+30+len(last_member.filename)+len(last_member.extra)+last_member.compress_size+32
    chunks=[]
    for valve in ('01','03','05'):
        pattern=(r'normal_' if split=='train' else '')+rf'id_{valve}_\d+\.wav'
        matches=sorted([x for x in index if re.fullmatch(pattern,Path(x.filename).name)
                        and f'valve/{split}/' in x.filename],key=lambda x:x.filename)
        if split=='train': matches=matches[:200]
        if len(matches)<200: raise ValueError(f'Too few {split} clips ID {valve}: {len(matches)}')
        print(split,valve,len(matches),flush=True)
        matches.sort(key=lambda x:x.header_offset)
        chunks.extend(matches[i:i+48] for i in range(0,len(matches),48))
    with cf.ThreadPoolExecutor(max_workers=7) as pool,sparse.open('r+b') as f:
        jobs={pool.submit(get,c[0].header_offset,offsets[c[-1].header_offset]):c[0].header_offset for c in chunks}
        for future in cf.as_completed(jobs):
            f.seek(jobs[future]); f.write(future.result().read_bytes())
    with zipfile.ZipFile(sparse) as z:
        for chunk in chunks:
            for item in chunk:
                path=root/'data'/'valve'/split/Path(item.filename).name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(z.read(item))

if __name__=='__main__':
    root=Path(sys.argv[1])
    root.mkdir(parents=True,exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(fetch,root,*args) for args in ARCHIVES]:
            future.result()
