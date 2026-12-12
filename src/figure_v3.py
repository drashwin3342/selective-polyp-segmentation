"""Plot all runs, mean and range. No raw images are published."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from compare import read
from prepare import OUT

def main():
    dest=OUT/'v3_study'
    table=read(dest/'metrics.csv')
    table=[r for r in table if r['policy']=='base']
    datasets=list(dict.fromkeys(r['dataset'] for r in table))
    labels={'Kvasir':'Kvasir-SEG','ETIS':'ETIS','ColonDB_archive':'ColonDB*'}
    s=['v1','v2','v2kd','v3']
    colors=['#92a5ae','#447d9c','#605697','#00765e']
    navy='#14364a'
    fig,axes=plt.subplots(1,2,figsize=(12,5.5))
    fig.subplots_adjust(left=.115,right=.93,top=.75,bottom=.25,wspace=.48)
    fig.text(.04,.902,'Base masks across three datasets',color=navy,weight='bold',size=19)
    fig.text(.04,.828,'Each dot shows one run. The green lines span three Version 3 seeds. Values label the Version 3 mean.',size=11,color='#42586a')
    for ax,k,title in zip(axes,['dice','small_dice'],['All annotations','Foreground below 5% of the image']):
        ax.set_title(title,loc='left',pad=12,color=navy,fontsize=12,weight='bold')
        ticks=[]
        for j,d in enumerate(datasets):
            rows=[r for r in table if r['dataset']==d]
            ticks.append(labels[d]+'\n'+str(rows[0]['n' if k=='dice' else 'small_n'])+' images')
            for i,tag in enumerate(s):
                vals=[float(r[k]) for r in rows if r['model']==tag]
                y=j+(i-1.5)*.165
                ax.plot([min(vals),max(vals)],[y,y],color=colors[i],lw=2)
                ax.scatter(vals,[y]*len(vals),c=colors[i],s=44,zorder=3,
                           label=['Version 1','Version 2','Version 2 + DINOv2','Version 3'][i] if j==0 else None)
                if tag=='v3':
                    ax.text(max(vals)+.026,y,f'{np.mean(vals):.3f}',ha='left',va='center',
                            weight='bold',color=colors[i],fontsize=10)
        ax.set_yticks(range(len(datasets)),ticks)
        ax.set_ylim(len(datasets)-.54,-.46)
        ax.set_xlim(0,1.04)
        ax.set_xlabel('Mean Dice',color=navy)
        ax.grid(axis='x',alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5,labelsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.086),ncol=4,frameon=False)
    fig.text(.04,.05,'* ColonDB uses reconstructed archive pairings. Kvasir and ETIS informed development. Earlier models have one seed each.',size=9,color='#475569')
    fig.savefig(dest/'base_comparison.png',dpi=125)
    plt.close(fig)

if __name__=='__main__':
    main()
