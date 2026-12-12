from pathlib import Path
import sys
import unittest
import csv
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from model import SelectiveRefiner, segmentation_loss, judge_loss
from evaluate import upper, calibrate, summarize
from prepare import MANIFEST

class PipelineTests(unittest.TestCase):
    def test_split(self):
        with MANIFEST.open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(set(r['id'] for r in rows)),1000)
        self.assertEqual(len(set(r['group'] for r in rows)),len(set((r['group'],r['split']) for r in rows)))
        self.assertEqual(sum(r['split']=='excluded' for r in rows),101)

    def test_calibration(self):
        self.assertGreater(upper(0,103),.05)
        self.assertLess(upper(0,104),.05)
        r=dict(gain=np.ones(120),harm=np.zeros(120),base=np.zeros(120),proposal=np.ones(120))
        self.assertIsNone(calibrate(r,np.arange(120)//2)[1])
        self.assertIsNotNone(calibrate(r,np.arange(120))[1])
        r['proposal'][:]=0
        r['base'][:]=1
        self.assertIsNone(calibrate(r,np.arange(120))[1])

    def test_metrics(self):
        r=dict(base=np.array([.6,.9]),proposal=np.array([.8,.8]),
               edit_failure=np.zeros(2),base_failure=np.ones(2))
        m=summarize(r,dict(always=np.ones(2,bool)),np.arange(2))[0]
        self.assertAlmostEqual(m['dice'],.8)
        self.assertEqual(m['harm_count'],1)

    def test_gradient_isolation_and_locality(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        for c in (1,3):
            net=SelectiveRefiner(c)
            x=torch.randn(2,c,65,67)
            y=torch.zeros(2,1,65,67)
            r=net(x,risk_limit=0)
            self.assertTrue(torch.equal(r['logits'],r['base']))
            self.assertTrue(torch.equal(r['base'][~r['band']],r['proposal'][~r['band']]))
            judge_loss(r,y).backward()
            self.assertIsNone(net.head.weight.grad)
            self.assertIsNotNone(net.judge[0].weight.grad)
            segmentation_loss(r,y).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

if __name__=='__main__':
    unittest.main()
