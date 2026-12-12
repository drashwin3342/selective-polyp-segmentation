import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from transfer import threshold,joint,policy,online,D,SEEDS
from transfer_summary import read,collect
from transfer_budget import matched

class TestTransfer(unittest.TestCase):
    def test_skip(self):
        a=np.array([-3,-2,-1,0,3,4])
        b=np.array([5,5,5,0,3,5])
        h,r=policy(a,b,3,-2)
        np.testing.assert_array_equal(h,[0,0,2,0,0,1])
        np.testing.assert_array_equal(r,[0,0,1,1,1,0])
        self.assertEqual(threshold(np.arange(50)),45)
        self.assertEqual(threshold(-np.arange(50)),0)
    def test_real_short_circuit(self):
        def call(x,base_only=True):return x
        def fail():raise AssertionError('unexpected second pass')
        for a in [-3.,-2.,4.]:
            mask,pick=online(call,torch.full((1,1,160,160),a),fail,3,-2)
            self.assertEqual(pick,int(a>3))
        mask,pick=online(call,torch.zeros(1,1,160,160),lambda:torch.full((1,1,256,256),4.),3,-2)
        self.assertEqual(pick,2)
        self.assertTrue(bool(mask.all()))

    @unittest.skipUnless((D/'budget.csv').exists(),'external results required')
    def test_tables(self):
        values=[];cost=[];discard=[];recover=[];alarms=[]
        for s in SEEDS:
            x=collect('PolypGen','v3',s)
            ok=(x['truth']>0)|np.char.startswith(x['id'],'negative_')
            self.assertEqual((len(ok),ok.sum()),(1608,1482))
            x={k:v[ok] for k,v in x.items()}
            pos=x['truth']>0
            self.assertEqual(pos.sum(),627)
            c=collect('Cecum','v3',s)
            sel=c['group']=='cal'
            t=threshold(joint(c['lo'][sel],c['hi'][sel],-2))
            a,b=x['lo'],x['hi']
            high=(a<=t)&(a>-2)&(b>t)
            low=a>t
            d=sum(2*x['tp'+i]*m/np.maximum(1,x['area'+i]+x['truth']) for i,m in [('1',low),('2',high)])
            values.append(d[pos].mean())
            alarms.append(((high|low)&~pos).sum())
            cost.append(((a<=t)&(a>-2)).sum())
            m,*_=matched(x,t)
            discard.append(m['lost'])
            recover.append(m['gained'])
        self.assertAlmostEqual(np.mean(values),.52004986,places=7)
        self.assertEqual((sum(cost),sum(discard),sum(recover),sum(alarms)),(1584,2,111,100))

    @unittest.skipUnless((D/'mapping.csv').exists(),'archive comparison required')
    def test_mapping(self):
        m=read('mapping')
        self.assertEqual(len(set(r['archive_id'] for r in m)),380)
        self.assertTrue(all(r['public_id']+'_colon'==r['archive_id'] for r in m))
        self.assertGreater(min(float(r['dice']) for r in m),.94)
