"""Render loss, signed changes and paired comparisons without patient images."""
import argparse,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare import OUT
from train import variant_arg, run_name

def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))

def main():
    parser=argparse.ArgumentParser()
    variant_arg(parser)
    parser.add_argument('--seed',type=int,default=7)
    args=parser.parse_args()
    d=OUT/run_name(args)
    log=read(d/'training.csv')
    cases=read(d/'cases.csv')
    stats=read(d/'metrics.csv')
    blue='#184E77'
    teal='#107466'
    red='#BD4827'
    plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                         'axes.spines.left':False,'axes.spines.bottom':False,'axes.titleweight':'bold'})
    fig,ax=plt.subplots(1,3,figsize=(13,4.8))
    fig.subplots_adjust(top=.72,bottom=.21,wspace=.53,left=.06,right=.97)
    fig.text(.04,.90,f'Kvasir-SEG   /   Selective refinement pilot   /   {args.variant.upper()}',fontsize=19,weight='bold',color=blue)
    fig.text(.04,.82,f'{len(cases)} pilot images    •    Seed {args.seed}    •    160 × 160 pixels    •    Internal evaluation only',color='#475569')
    ax[0].plot([int(r['epoch']) for r in log],[float(r['loss']) for r in log],color=blue,lw=2)
    ax[0].set(title='Training loss',xlabel='Epoch')
    delta=np.sort([float(r['proposal'])-float(r['base']) for r in cases])
    ax[1].bar(np.arange(len(delta)),delta,color=[teal if x>=0 else red for x in delta],width=1)
    ax[1].set(title='Dice change after editing',xlabel='Images sorted by change')
    for y in [-.02,.02]:
        ax[1].axhline(y,color='gray',linestyle=':',linewidth=.8)
    rows=stats[1:]
    for i,r in enumerate(rows):
        mid,low,high=[float(r[k]) for k in ['delta_vs_base','ci_low','ci_high']]
        ax[2].plot([low,high],[i,i],lw=2,color=blue)
        ax[2].scatter(mid,i,color=blue)
    ax[2].set_yticks(range(len(rows)),['Always','Learned','Entropy','Calibrated','Oracle'])
    ax[2].invert_yaxis()
    ax[2].axvline(0,color='gray',ls=':')
    ax[2].set(title='Mean change vs. base',xlabel='Dice change and 95% interval')
    for a in ax:
        a.grid(axis='y',alpha=.18)
        a.tick_params(length=0,pad=5)
    fig.text(.04,.04,'Dotted horizontal lines mark ±0.02 Dice. Intervals use paired group bootstrap. The oracle requires ground truth.',fontsize=9,color='#475569')
    fig.savefig(d/'pilot.png',dpi=150)
    plt.close(fig)

if __name__=='__main__':
    main()
