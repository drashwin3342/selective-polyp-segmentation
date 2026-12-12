"""Generate clean, editable-vector source plots and print-resolution PNGs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from compare import read
from prepare import OUT,ROOT
dest=ROOT/'generated'
dest.mkdir(parents=True,exist_ok=True)
navy='#17324E'
green='#006C67'
gold='#A33F18'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                     'text.color':navy,'axes.labelcolor':navy,'svg.fonttype':'none'})

def save(fig,name):
    for ext in ['png','svg']:
        fig.savefig(dest/(name+'.'+ext),dpi=360,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)

def diagram():
    f,ax=plt.subplots(figsize=(3.4,3.35))
    ax.set_xlim(0,10)
    ax.set_ylim(0,10)
    ax.axis('off')
    def box(x,y,w,h,text,c=navy,bg='#F3F6F8'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05,rounding_size=.14',lw=.8,ec=c,fc=bg))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=7.5,color=c)
    def arrow(x,y,X,Y):
        ax.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',color=navy,lw=.85,shrinkA=1,shrinkB=1))
    box(.15,8,9.7,1.72,'Calibration on 50 normal images\nScore both scales with shared weights.\nRank the larger score from each pair.',green,'#EAF6F2')
    arrow(5,8,5,7.2)
    box(.15,5.48,9.7,1.65,'First pass at 160 × 160\nDoes the local mean exceed the\n46th calibration score?',navy)
    arrow(2.35,5.45,2.35,4.22)
    arrow(7.4,5.45,7.4,4.22)
    ax.text(2.6,4.73,'Yes',color=green)
    ax.text(7.65,4.73,'No',color=gold)
    box(.14,2.65,4.3,1.55,'Keep the first\nmask',green,'#EAF6F2')
    box(4.95,2.65,4.92,1.55,'Retry at 256 × 256\nSame threshold')
    arrow(6,2.6,6,1.5)
    arrow(9,2.6,9,1.5)
    ax.text(5,1.9,'Pass',color=green)
    ax.text(8.06,1.9,'Fail',color=gold)
    box(2.65,.12,4.12,1.36,'Use the second\nmask',green,'#EAF6F2')
    box(7.1,.12,2.8,1.36,'Empty\nmask',gold,'#FFF3ED')
    save(f,'decision')

def plot():
    f,axes=plt.subplots(1,2,figsize=(3.7,2.75),sharey=True)
    rr=read(OUT/'dual_scale'/'metrics.csv')
    ons=read(OUT/'recovery'/'metrics.csv')
    for a,d in zip(axes,['ETIS','ColonDB_archive']):
        for j,(db,rule,label,color,mk) in enumerate([(rr,'base','Base',navy,'o'),(ons,'scale_empty','Retry',gold,'s'),(ons,'scale_rank','Added',green,'^'),(rr,'joint','Joint','#78458C','D')]):
            def col(dataset,k):
                return np.array([float(r[k]) for r in db if r['dataset']==dataset and r['policy']==rule])
            x=col('Normal','nonempty')*2
            y=col(d,'dice')
            a.scatter(x,y,marker=mk,c=color,s=11,alpha=.42)
            a.scatter(x.mean(),y.mean(),marker=mk,c=color,s=29,label=label)
        a.set_title(d.split('_')[0],fontsize=9,fontweight='bold')
        a.set_xlim(-3,94)
        a.set_xticks([0,40,80])
        a.set_ylim(.30,.77)
        a.grid(color='#DDE5E8',lw=.5)
        a.set_axisbelow(True)
    axes[0].set_ylabel('Mean Dice')
    f.subplots_adjust(bottom=.30,wspace=.18)
    f.text(.55,.145,'Controls with any foreground (%)',ha='center',fontsize=7.6)
    f.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,columnspacing=.65,handletextpad=.2,fontsize=7)
    save(f,'tradeoff')

if __name__=='__main__':
    diagram()
    plot()
