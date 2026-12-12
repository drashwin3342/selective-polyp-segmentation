"""Plot matched mean Dice and harmful edit counts from the evaluated checkpoints."""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare import OUT
from compare import read

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=7)
    a=parser.parse_args()
    dest=OUT/f'comparison_seed{a.seed}'
    rows=read(dest/'comparison.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5.1))
    fig.subplots_adjust(left=.075,right=.97,bottom=.26,top=.73,wspace=.22)
    navy='#173757'
    labels=['Original','Version 2','Version 2 + DINOv2']
    colors=['#9DAFBE','#12796E','#4356A2']
    fig.text(.055,.9,'Polyp segmentation   /   Matched comparison',weight='bold',size=18,color=navy)
    fig.text(.055,.825,f'Kvasir-SEG training only    •    160 × 160 pixels    •    Seed {a.seed}    •    Teacher used only in training',size=10,color='#475569')
    for ax,data in zip(axes,['Kvasir','ETIS']):
        cohort=[r for r in rows if r['dataset']==data]
        ax.set_title(f"{data}   /   {cohort[0]['n']} annotations",loc='left',size=12,weight='bold',color=navy)
        for j,key in enumerate(['v1','v2','v2kd']):
            sub=[r for r in cohort if r['model']==key]
            vals=[float(r['dice']) for r in sub]
            bars=ax.bar(np.arange(3)+(j-1)*.28,vals,.265,label=labels[j],color=colors[j])
            ax.bar_label(bars,fmt='%.3f',padding=4,fontsize=9)
        ax.set_xticks(range(3),['Base','Always edit','Learned choice'])
        ax.set_ylim(0,1)
        ax.set_ylabel('Mean Dice')
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.095),ncol=3,frameon=False)
    fig.text(.055,.045,'Kvasir is a reused development split. ETIS contains related frames and repeated images. Scores use all annotations.',size=9,color='#475569')
    fig.savefig(dest/'comparison.png',dpi=120)
    plt.close(fig)

if __name__=='__main__':
    main()
