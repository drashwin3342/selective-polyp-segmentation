"""Verify routing and recompute the main paper results from the paired records."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from dual_scale import cascade,peak,accept
from recovery_eval import cutoff,combine
from compare import read
from prepare import OUT
from recovery_train import Localizer,objective

class TestRecovery(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_order_and_ties(self):
        self.assertEqual(cutoff(np.arange(1,51)),46)
        self.assertEqual(cutoff(np.arange(5)),float('inf'))
        x=torch.ones(2,1,6,6)*.75
        self.assertFalse(accept(x,.75).any())

    def test_joint_identity(self):
        x,y=torch.rand(200,1,12,12),torch.rand(200,1,12,12)
        a,_=cascade(x,y,.74)
        b,_=cascade(y,x,.74)
        self.assertTrue(torch.equal(a.flatten(1).any(1),b.flatten(1).any(1)))
        self.assertTrue(torch.equal(a.flatten(1).any(1),torch.maximum(peak(x),peak(y))>.74))
        both=(peak(x)>.74)&(peak(y)>.74)
        self.assertTrue(torch.equal(a[~both],b[~both]))

    def test_preservation(self):
        x,y=torch.rand(8,1,5,5)>.8,torch.rand(8,1,5,5)
        x[:3]=False
        z=combine(x,y,0.)
        self.assertTrue(torch.equal(z[:3],y[:3]>.5))
        self.assertTrue(torch.equal(z[3:],x[3:]))

    def test_gradients(self):
        m=Localizer()
        out,loc=m(torch.randn(2,3,64,64))
        loss=objective(out,loc,torch.zeros_like(out))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_paper_values(self):
        for folder,policy,dice,alarms in [('recovery','base',.5211,[17,20,21]),
                                          ('recovery','scale_empty',.5967,[32,42,42]),
                                          ('recovery','scale_rank',.5760,[18,24,24]),
                                          ('dual_scale','joint',.3934,[2,3,2])]:
            records=[r for r in read(OUT/folder/'cases.csv') if r['policy']==policy]
            pos=[r for r in records if r['dataset']=='ETIS']
            self.assertEqual(len(pos),196*3)
            self.assertAlmostEqual(np.mean([2*int(r['tp'])/(int(r['gt'])+int(r['pred'])) for r in pos]),dice,places=4)
            for j,seed in enumerate([7,17,27]):
                neg=[r for r in records if r['dataset']=='Normal' and int(r['seed'])==seed]
                self.assertEqual(len(neg),50)
                self.assertEqual(sum(int(r['pred'])>0 for r in neg),alarms[j])
