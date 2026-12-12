"""Extract registered mask examples from a fixed checkpoint, keeping all images local."""
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transfer import D,DATA,ROOT,model,grid,images,write_csv
from transfer_summary import read,collect
@torch.no_grad()
def main():
    (ROOT/'generated').mkdir(exist_ok=True)
    torch.set_num_threads(4)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    m=model('v3',7,dev)
    x=collect('PolypGen','v3',7)
    cache=np.load(DATA/'PolypGen.npz')
    a,b=x['lo'],x['hi']
    t=float(next(r['full'] for r in read('thresholds') if r['model']=='v3' and r['seed']=='7'))
    y=cache['y']
    fg=x['truth']>0
    assert np.array_equal(x['id'],cache['ids'])
    def first(test):return int(np.flatnonzero(test)[0])
    ids=[first(fg&(a<=t)&(a>-2)&(b>t)&(x['tp2']>0)),first(np.char.startswith(x['id'],'negative_')&(a<=-2)&(b>t)),first(fg&(a<=-2)&(b>t)&(x['tp2']>0))]
    plt.rcParams.update({'font.family':'Arial','font.size':8,'svg.fonttype':'none'})
    fig,axes=plt.subplots(3,3,figsize=(3.42,3.61))
    fig.subplots_adjust(wspace=.09,hspace=.29,left=.03,right=.985,bottom=.069,top=.926)
    for ax,title in zip(axes[0],['Input','Low mask','High mask']):ax.set_title(title,fontsize=8,pad=3)
    examples=[]
    low=cache['x'];high=cache['big']
    for row,i,tag in zip(axes,ids,['Retry','Stop','Stop']):
        start=i//8*8
        masks=[(grid(m,images(arr[start:start+8]).to(dev))[i-start,0]>0).cpu().numpy() for arr in (low,high)]
        assert all(int(z.sum())==int(x['area'+str(k+1)][i]) and int((z&y[i]).sum())==int(x['tp'+str(k+1)][i]) for k,z in enumerate(masks))
        for j,ax in enumerate(row):
            ax.set_xticks([]);ax.set_yticks([])
            for sp in ax.spines.values():sp.set_visible(False)
            if j==0:
                ax.imshow(low[i]);ax.set_xlabel(tag,labelpad=1)
            else:
                z=masks[j-1]
                ax.imshow(z.astype(float),cmap='Blues',vmin=-.08,vmax=1.19,interpolation='nearest')
                if y[i].any():ax.contour(y[i],levels=[.5],colors=['#db5800'],linewidths=1.2)
                ax.set_xlabel(('a = ' if j==1 else 'b = ')+f'{[a,b][j-1][i]:.2f}'.replace('-','−'),labelpad=1)
        examples.append(dict(id=x['id'][i],seed=7,index=i,decision=tag,low=a[i],high=b[i],dice_high=2*x['tp2'][i]/(x['truth'][i]+x['area2'][i])))
    write_csv(D/'examples.csv',examples)
    for ext in ('svg','png'):
        fig.savefig(ROOT/('generated/examples.'+ext),bbox_inches='tight',pad_inches=.02,dpi=600)

if __name__=='__main__':main()
