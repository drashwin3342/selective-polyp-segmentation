"""Reproduce the revised study in a fresh directory without modifying the reference files."""
from pathlib import Path
import argparse, csv, hashlib, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parent
SEEDS = (7,17,27)
ARCHIVE = '03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7'

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def verify():
    with (ROOT/'checksums.csv').open(newline='') as stream:
        files = list(csv.DictReader(stream))
    bad = [r['file'] for r in files if not (ROOT/r['file']).is_file() or digest(ROOT/r['file'])!=r['sha256']]
    if bad:
        raise SystemExit('Missing or modified release files: '+', '.join(bad))
    print(f'Verified {len(files)} files including all final weights.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['verify','summary','setup','prepare','train','evaluate','analysis'])
    p.add_argument('--run', default='review', help='Unique name under runs/')
    p.add_argument('--from-scratch',action='store_true',help='setup only: omit existing weights for retraining')
    p.add_argument('--offline',action='store_true',help='prepare only: use existing source data')
    a=p.parse_args()
    if not a.run or not a.run.replace('_','').replace('-','').isalnum():
        p.error('Use letters, digits, underscores or dashes for the run name')
    if a.from_scratch and a.action!='setup': p.error('--from-scratch is for setup')
    if a.offline and a.action!='prepare': p.error('--offline is for prepare')
    work=ROOT/'runs'/a.run
    def call(script,*args):
        print('Running',script,*args,flush=True)
        subprocess.run([sys.executable,'-u',str(work/'src'/(script+'.py')),*map(str,args)],cwd=work,check=True)
    def copy(name):
        dst=work/name
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(ROOT/name,dst)
    if a.action in ('verify','summary','setup'):
        verify()
        if a.action=='verify':return
        work.mkdir(parents=True,exist_ok=False)
        shutil.copytree(ROOT/'src',work/'src',ignore=shutil.ignore_patterns('__pycache__'))
        for folder in ('data','weights','results/transfer'):
            (work/folder).mkdir(exist_ok=True,parents=True)
        if a.action=='summary':
            for f in (ROOT/'results/transfer').glob('*.csv'):
                if f.name not in ('summary.csv','byseed.csv','thresholds.csv','intervals.csv','groups.csv','leaveout.csv','conflicts.csv','budget.csv','budget_intervals.csv'):
                    copy(f.relative_to(ROOT))
        else:
            for name in ('split.csv','normal_split.csv','normal_controls.csv'):copy('results/'+name)
            if not a.from_scratch:
                for f in (ROOT/'weights').glob('*/*.pt'):copy(f.relative_to(ROOT))
                for key in ('v3_seed7','v3_seed17','v3_seed27','v2_seed7','v2kd_seed7'):
                    for file in ('policy.json','config.json'):copy(f'results/{key}/{file}')
            print('Place input files in',work/'data')
            return
    elif not (work/'src').is_dir():
        p.error('Use setup with this run name first')
    if a.action=='prepare':
        if digest(work/'data/kvasir-seg.zip')!=ARCHIVE:
            raise ValueError('Expected the original Kvasir-SEG ZIP. See DATASETS.md.')
        call('prepare')
        if not a.offline:
            call('normal_controls')
            call('external_fetch')
            call('external_fetch',1600000000)
        if not (work/'data/recovery_eval.npz').exists(): call('prepare_controls')
        call('external_data')
        for name in ('PolypGen','CVC-300','CVC-ClinicDB','CVC-ColonDB'):
            def hashes(base):
                with (base/f'results/transfer/{name}.csv').open(newline='') as f:
                    return {r['id']:(r['image_sha256'],r['mask_sha256'],r['keep']) for r in csv.DictReader(f)}
            if hashes(work)!=hashes(ROOT):
                raise ValueError('Input mismatch for '+name)
        print('External image and mask identifiers and hashes match the release.')
        return
    if a.action=='train':
        if any((work/'weights').iterdir()):raise FileExistsError('Use a new setup --from-scratch run.')
        for seed in SEEDS:
            call('train','--variant','v3','--seed',seed,'--batch',16,'--epochs',30)
            call('evaluate','--variant','v3','--seed',seed)
        call('lraspp_study')
        call('teacher')
        for variant in ('v2','v2kd'):
            call('train','--variant',variant,'--seed',7,'--batch',8,'--epochs',30)
            call('evaluate','--variant',variant,'--seed',7)
        return
    if a.action=='evaluate':
        if any((work/'results/transfer').glob('Cecum_*_*.csv')):
            raise FileExistsError('Use a fresh setup to avoid reusing old scores, or analysis to reuse them.')
        call('transfer')
    call('transfer_summary')
    call('transfer_budget')
    call('transfer_figures')
    if a.action=='evaluate':
        call('transfer_extra')
        call('transfer_examples')
    print('Results:',work/'results/transfer')
    if a.action=='summary':
        with (work/'results/transfer/summary.csv').open(newline='') as f:
            row=next(r for r in csv.DictReader(f) if r['dataset']=='PolypGen' and r['model']=='v3' and r['policy']=='gated')
        if abs(float(row['dice'])-.5200498636461854)>1e-8 or abs(float(row['alarm'])-100/2565)>1e-8:
            raise ValueError('Unexpected gated result')
        print('PolypGen Dice',row['dice'],'alarm fraction',row['alarm'])

if __name__=='__main__':
    main()
