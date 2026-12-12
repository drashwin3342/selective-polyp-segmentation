"""Read bounded ranges from two public archives. No code or model objects are extracted."""
from concurrent.futures import ThreadPoolExecutor
from prepare import DATA
import requests,time,tarfile,io,zipfile,hashlib
from pathlib import Path
from PIL import Image
base="https://huggingface.co/datasets/"
pg=base+"EmpyreanCz/PolypGen2021-processed/resolve/50abe2e422/PolypGen2021.tar"
cvc=base+"doantrongthai/Polyp_Segmentation/resolve/02b7a6af20/dataset.zip"
def get(url,a,b):
    for k in range(5):
        try:
            r=requests.get(url,headers={"Range":f"bytes={a}-{b-1}"},stream=True,timeout=65)
            assert r.status_code==206 and r.headers["Content-Range"].startswith(f"bytes {a}-{b-1}/")
            buf=r.content
            assert len(buf)==b-a
            return buf
        except Exception:
            if k==4: raise
            time.sleep(2+k*2)

def download(url,n,prefix):
    step=16000000
    root=DATA/prefix
    root.mkdir(exist_ok=True,parents=True)
    def block(i):
        f=root/str(i)
        b=min(i+step,n)
        if not f.exists() or f.stat().st_size!=b-i:
            f.write_bytes(get(url,i,b))
        print(prefix,i,flush=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(block,range(0,n,step)))
def clinical():
    download(cvc,117553102,'cvc_parts')
    folder=DATA/'cvc_parts'
    last=get(cvc,1106238189,1108338189)
    z=zipfile.ZipFile(io.BytesIO(last))
    z.fp=io.BytesIO(b''.join(f.read_bytes() for f in sorted(folder.iterdir(),key=lambda p:int(p.name))))
    for obj in z.infolist():
        if obj.is_dir() or not obj.filename.startswith('dataset/TestDataset/CVC-'):continue
        obj.header_offset+=1106238189
        if hasattr(obj,'_end_offset'):obj._end_offset+=1106238189
        f=DATA/'cvc_public'/Path(obj.filename).relative_to('dataset/TestDataset')
        assert f.resolve().is_relative_to((DATA/'cvc_public').resolve())
        f.parent.mkdir(exist_ok=True,parents=True)
        f.write_bytes(z.read(obj))
    print('CVC ready')
def stream(n):
    download(pg,n,'pg_parts')
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:stream(int(sys.argv[1]))
    else:clinical()
