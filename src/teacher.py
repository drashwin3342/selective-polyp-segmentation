"""Training-only DINOv2-S/14 feature cache for the fixed Kvasir split.

Standalone inference for one pinned F32 safetensors file. Interpolate the
37 x 37 positional grid to 16 x 16. Never loads remote Python or pickle.
"""
import hashlib, json, time
import torch
import torch.nn.functional as F
import numpy as np
from train import dataset, split
from prepare import MANIFEST, DATA

SHA='ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'

def read_teacher(device):
    buf=(DATA/'dinov2-small.safetensors').read_bytes()
    if hashlib.sha256(buf).hexdigest()!=SHA:
        raise ValueError('Expected the pinned facebook/dinov2-small safetensors SHA256')
    offset=8+int.from_bytes(buf[:8],'little')
    params={}
    for k,meta in json.loads(buf[8:offset]).items():
        if k=='__metadata__':
            continue
        assert meta['dtype']=='F32'
        i,j=meta['data_offsets']
        arr=np.frombuffer(buf[offset+i:offset+j],dtype='<f4').copy().reshape(meta['shape'])
        params[k]=torch.from_numpy(arr).to(device)
    return params

def features(x,w):
    def params(k):
        return w[k+'.weight'], w[k+'.bias']
    def norm(z,k):
        return F.layer_norm(z,(384,),*params(k),eps=1e-6)
    b=len(x)
    mu=x.new_tensor([.485,.456,.406])[None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    x=F.interpolate(((x+1)/2-mu)/std,224,mode='bicubic',align_corners=False)
    z=F.conv2d(x,*params('embeddings.patch_embeddings.projection'),stride=14)
    z=torch.cat([w['embeddings.cls_token'].expand(b,-1,-1),z.flatten(2).transpose(1,2)],1)
    pos=w['embeddings.position_embeddings']
    grid=pos[:,1:].transpose(1,2).reshape(1,384,37,37)
    grid=F.interpolate(grid,16,mode='bicubic',align_corners=False)
    z=z+torch.cat([pos[:,:1],grid.flatten(2).transpose(1,2)],1)
    for i in range(12):
        root=f'encoder.layer.{i}.'
        t=norm(z,root+'norm1')
        q,k,v=[F.linear(t,*params(root+'attention.attention.'+name)).reshape(b,-1,6,64).transpose(1,2)
               for name in ('query','key','value')]
        att=((q@k.transpose(-1,-2))/8).softmax(-1)
        t=(att@v).transpose(1,2).reshape(b,-1,384)
        z=z+w[root+'layer_scale1.lambda1']*F.linear(t,*params(root+'attention.output.dense'))
        t=F.gelu(F.linear(norm(z,root+'norm2'),*params(root+'mlp.fc1')))
        z=z+w[root+'layer_scale2.lambda1']*F.linear(t,*params(root+'mlp.fc2'))
    z=norm(z,'layernorm')[:,1:].transpose(1,2).reshape(b,384,16,16)
    return F.normalize(F.adaptive_avg_pool2d(z,10),dim=1)

@torch.no_grad()
def main():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    x,_,rows,sha=dataset()
    idx=split(rows,'train')
    w=read_teacher(device)
    start=time.time()
    cache=[]
    for i in range(0,len(idx),2):
        z=features(x[idx[i:i+2]].to(device),w)
        cache.append(z.half().cpu())
        if i%100==0:
            print(i,round(time.time()-start,1))
    out=torch.cat(cache)
    assert torch.isfinite(out).all() and out.shape==(len(idx),384,10,10)
    np.savez(DATA/'teacher.npz',z=out.numpy(),ids=idx,sha=sha,
             manifest=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
             seconds=time.time()-start,teacher=SHA)
    print('Cached',out.shape,time.time()-start)

if __name__=='__main__':
    main()
