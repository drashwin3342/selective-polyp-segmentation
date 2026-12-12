"""Export binary masks for research inspection from a trusted local checkpoint."""
import argparse, json, hashlib
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from train import variant_arg, build, run_name
from prepare import ROOT, OUT

def main():
    p=argparse.ArgumentParser()
    variant_arg(p)
    p.add_argument('image',type=Path)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--base-only',action='store_true',help='V3: skip locator, correction and judge')
    p.add_argument('--mask-threshold',type=float,default=.5,help='Probability cutoff for V3 base-only mode')
    a=p.parse_args()
    if a.base_only and a.variant!='v3':
        p.error('--base-only requires --variant v3')
    if not 0<a.mask_threshold<1 or (a.mask_threshold!=.5 and not a.base_only):
        p.error('Choose a threshold between 0 and 1 with --base-only')
    torch.set_num_threads(4)
    name=run_name(a)
    path=ROOT/'weights'/name/'complete.pt'
    policy=json.loads((OUT/name/'policy.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=policy['checkpoint_sha256']:
        raise ValueError('Weights differ from evaluated checkpoint')
    model=build(a.variant)
    model.load_state_dict(torch.load(path,map_location='cpu'))
    model.eval()
    im=Image.open(a.image).convert('RGB')
    x=torch.from_numpy(np.array(im.resize((160,160),Image.Resampling.BILINEAR))).permute(2,0,1)
    chosen=policy['selected']
    if a.base_only:
        with torch.no_grad():
            z=model(x[None].float()/127.5-1,base_only=True)
        a.output.mkdir(parents=True,exist_ok=False)
        mask=Image.fromarray((z[0,0].sigmoid().numpy()>a.mask_threshold).astype('uint8')*255)
        (a.output/'settings.json').write_text(json.dumps(dict(seed=a.seed,threshold=a.mask_threshold)))
        mask.resize(im.size,Image.Resampling.NEAREST).save(a.output/'base.png')
        return
    with torch.no_grad():
        r=model(x[None].float()/127.5-1)
    gain=r['gain'].item()
    risk=r['harm'].sigmoid().item()
    accept=bool(chosen and gain>chosen['gain'] and risk<chosen['risk'])
    masks={'base':r['base'],'proposal':r['proposal'],'learned':r['logits'],
           'calibrated':r['proposal'] if accept else r['base']}
    if 'locator' in r:
        masks['coarse_locator']=r['locator']
    a.output.mkdir(parents=True,exist_ok=False)
    for k,z in masks.items():
        mask=Image.fromarray((z[0,0].numpy()>0).astype('uint8')*255)
        mask.resize(im.size,Image.Resampling.NEAREST).save(a.output/(k+'.png'))
    record=dict(predicted_gain=gain,estimated_harm=risk,learned_accept=r['accepted'].item(),
                calibrated_accept=accept,base_failure_score=r['base_failure'].sigmoid().item(),
                proposal_failure_score=r['edit_failure'].sigmoid().item())
    (a.output/'scores.json').write_text(json.dumps(record,indent=2))
    print(record)

if __name__=='__main__':
    main()
