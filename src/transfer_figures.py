"""Build 600-dpi and vector versions of the IEEE figures from case-level outputs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter
from transfer_summary import read,collect
from transfer import ROOT,SEEDS
import numpy as np
output=ROOT/'generated'
output.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','axes.labelcolor':'#172639','text.color':'#172639'})
ink='#183653';teal='#09695E';rust='#9E4516'
def save(fig,key):
    for ext in ['png','svg']:
        fig.savefig(output/(key+'.'+ext),dpi=600,pad_inches=.025,bbox_inches='tight')
    plt.close(fig)
fig,ax=plt.subplots(figsize=(3.44,1.86))
ax.set(xlim=(0,1),ylim=(0,1))
ax.axis('off')
def box(x,y,w,h,txt,cl=ink,fc='white'):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.008,rounding_size=0.016',ec=cl,fc=fc,lw=.8))
    ax.text(x,y,txt,ha='center',va='center',color=cl,fontsize=8)
def link(a,b):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=.8,color=ink,shrinkA=0,shrinkB=1))
box(.5,.90,.7,.14,'160 × 160 pass     •     score $a$',ink,'#edf2f6')
for x in [.14,.5,.86]:
    ax.plot([.5,.5,x],[.82,.757,.757],lw=.8,c=ink)
    link((x,.757),(x,.65))
for x,c,s in [(.14,r'$a\leq g$','Empty mask'),(.5,r'$g<a\leq t$','256 × 256 pass'),(.86,r'$a>t$','First mask')]:
    box(x,.51,.31 if x==.5 else .25,.255,c+'\n'+s,teal if x==.5 else ink,'#e9f5f2' if x==.5 else 'white')
for x,c,s in [(.3,r'$b\leq t$','Empty mask'),(.7,r'$b>t$','Second mask')]:
    ax.plot([.5,.5,x],[.37,.311,.311],lw=.8,c=ink)
    link((x,.311),(x,.245))
    box(x,.126,.342,.202,c+'\n'+s,teal)
save(fig,'decision')
bins=np.array([-np.inf,-6,-4,-2,0,2,4,np.inf])
n=np.zeros(7);hits=n.copy();gain=n.copy()
for s in SEEDS:
    r=collect('PolypGen','v3',s)
    t=float(next(x['full'] for x in read('thresholds') if x['model']=='v3' and int(x['seed'])==s))
    a,b=r['lo'],r['hi']
    valid=(r['truth']>0)|np.char.startswith(r['id'],'negative_')
    for i in range(7):
        idx=valid&(a<=t)&(a>bins[i])&(a<=bins[i+1])
        n[i]+=idx.sum()
        hits[i]+=(idx&(r['tp2']>0)&(b>t)).sum()
        gain[i]+=(idx&(r['truth']==0)&(b>t)).sum()
print(n,hits,gain)
fig,ax=plt.subplots(figsize=(3.32,1.97))
xx=np.arange(7)
ax.bar(xx,n,color='#d9e3eb',edgecolor=ink,lw=.6)
ax.set(ylim=(0,max(n)*1.19),ylabel='Potential retries',xlabel='First-pass score interval')
ax.set_xticks(xx,['≤−6','−6 to\n−4','−4 to\n−2','−2 to\n0','0 to\n2','2 to\n4','>4'])
ax.axvline(2.5,color=rust,lw=1,ls='--')
for i in xx:
    ax.text(i,n[i]+max(n)*.04,str(int(hits[i])),ha='center',color=teal,fontweight='bold')
ax.text(2.7,max(n)*1.04,'Retry region',color=rust)
save(fig,'opportunity')
data=[r for r in read('groups') if r['model']=='v3' and r['policy']=='gated' and r['alarm']]
data.sort(key=lambda r:int(r['group'][3:]))
fig,ax=plt.subplots(figsize=(3.36,1.79))
ys=np.array([float(r['alarm']) for r in data])
xx=np.arange(1,len(ys)+1)
ax.bar(xx,ys*100,color=[rust if x>.1 else ink for x in ys],width=.74)
ax.axhline(10,lw=.85,ls='--',c=rust)
ax.axhline(100*100/2565,lw=.85,ls=':',c=ink)
ax.set(ylabel='Alarm rate (%)',xlabel='Negative sequence identifier',ylim=(0,28),xlim=(.25,23.75))
ax.set_xticks(xx[::2])
ax.set_yticks([0,5,10,15,20,25])
save(fig,'groups')
