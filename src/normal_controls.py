"""Obtain only the normal-cecum category from the San-D Kvasir V2 mirror."""
from pathlib import Path
import hashlib,io
from concurrent.futures import ThreadPoolExecutor
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from PIL import Image
import numpy as np
from prepare import DATA,OUT
from evaluate import write_csv

def get(url):
    with requests.Session() as s:
        s.mount('https://',HTTPAdapter(max_retries=Retry(total=2,backoff_factor=1,status_forcelist=(429,502,503,504))))
        r=s.get(url,timeout=35)
        r.raise_for_status()
        return r

def main():
    folder='kvasir-dataset-v2/normal-cecum/'
    repo='San-D/Kvasir_V2'
    revision='7121044'
    records=get('https://huggingface.co/api/datasets/'+repo+'/tree/'+revision+'/'+folder.rstrip('/')).json()
    files=sorted([r['path'] for r in records if r['path'].startswith(folder) and r['path'].endswith('.jpg')])
    assert len(files)==100
    local=DATA/'normal_cecum'
    local.mkdir(exist_ok=True,parents=True)
    def obtain(path):
        target=local/Path(path).name
        if not target.exists():
            content=get('https://huggingface.co/datasets/'+repo+'/resolve/'+revision+'/'+path).content
            Image.open(io.BytesIO(content)).verify()
            target.write_bytes(content)
        return dict(id=target.stem,sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(obtain,files))
    write_csv(OUT/'normal_controls.csv',rows)
    print('Downloaded',len(rows),'unique',len(set(r['sha256'] for r in rows)))
if __name__=='__main__':
    main()
