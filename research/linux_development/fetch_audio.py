"""Fetch the required ZIP entries from the official DCASE archive using HTTP ranges."""
import argparse
import concurrent.futures
import pathlib
import re
import subprocess
import zipfile

URL = 'https://zenodo.org/records/3678171/files/dev_data_valve.zip?download=1'
SIZE = 1013925627
IDS = ('00','02','04','06')

def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    def get(start, end):
        path = directory / f'bytes-{start}-{end}'
        if path.exists() and path.stat().st_size == end-start+1:
            return path
        temporary = path.with_suffix('.partial')
        headers = path.with_suffix('.headers')
        subprocess.run(['curl','-fsSL','--retry','1','--max-time','90','--range',
                        f'{start}-{end}','-D',str(headers),'-o',str(temporary),
                        URL+f'&pilot={start}-{end}'], check=True)
        if f'content-range: bytes {start}-{end}/{SIZE}' not in headers.read_text().lower():
            raise ValueError(f'Unexpected Content-Range for {path.name}')
        if temporary.stat().st_size != end-start+1:
            raise ValueError(f'Unexpected length for {path.name}')
        temporary.replace(path)
        return path
    start = SIZE-1000000
    index = get(start, SIZE-1)
    sparse = directory/'sparse.zip'
    with sparse.open('wb') as f:
        f.seek(start)
        f.write(index.read_bytes())
    with zipfile.ZipFile(sparse) as z:
        items = sorted(z.infolist(), key=lambda x: x.header_offset)
    end_offsets = {item.header_offset: next_item.header_offset-1 for item,next_item in zip(items,items[1:])}
    groups, audit = [], []
    for valve in IDS:
        for split, label in [('train','normal'),('test','normal'),('test','anomaly')]:
            prefix = f'valve/{split}/{label}_id_{valve}_'
            matches = [i for i in items if i.filename.startswith(prefix) and i.filename.endswith('.wav')]
            audit.append(f'{valve},{split},{label},{len(matches)}')
            if split == 'train':
                matches = sorted(matches,key=lambda i:i.filename)[:200]
            if not matches:
                raise ValueError(f'Missing {prefix}')
            matches.sort(key=lambda i:i.header_offset)
            groups.extend(matches[i:i+48] for i in range(0,len(matches),48))
    (directory/'archive_counts.csv').write_text('valve,partition,label,archive_count\n'+'\n'.join(audit)+'\n')
    spans = [(g[0].header_offset,end_offsets[g[-1].header_offset]) for g in groups]
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool, sparse.open('r+b') as file:
        futures={pool.submit(get,a,b):a for a,b in spans}
        for future in concurrent.futures.as_completed(futures):
            file.seek(futures[future])
            file.write(future.result().read_bytes())
    with zipfile.ZipFile(sparse) as z:
        for group in groups:
            for item in group:
                target = directory/'data'/item.filename
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(z.read(item))
    print(f'Extracted {sum(map(len,groups))} CRC-verified clips',flush=True)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=pathlib.Path)
    fetch(parser.parse_args().directory)
