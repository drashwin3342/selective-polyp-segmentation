import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from model_v2 import RefinerV2,loss_v2
from model import judge_loss

class V2Tests(unittest.TestCase):
    def test_recovery_and_removal(self):
        base=torch.full((1,1,25,25),-4.)
        base[:,:,12,12]=4
        actions=torch.zeros(1,5,25,25)
        actions[:,:2]=6
        actions[:,4]=20
        r=RefinerV2.correct(base,actions)
        self.assertTrue(r['proposal'][0,0,0,0]>0)
        self.assertTrue(r['proposal'][0,0,12,12]<0)
        self.assertTrue((r['wide']>=r['narrow']).all())
        self.assertGreater(r['wide'].sum(),r['narrow'].sum())
        base.fill_(-4)
        self.assertTrue((RefinerV2.correct(base,actions)['proposal']>0).all())

    def test_gradient_and_size(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        for channels in (1,3):
            model=RefinerV2(channels)
            self.assertLess(sum(p.numel() for p in model.parameters()),2000000)
            x=torch.randn(2,channels,65,67)
            y=torch.zeros(2,1,65,67)
            y[0,:,12:32,8:24]=1
            r=model(x,risk_limit=0.)
            self.assertTrue(torch.equal(r['base'],r['logits']))
            self.assertEqual(r['proposal'].shape,y.shape)
            self.assertTrue((r['alpha']>=0).all() and (r['alpha']<=1.00001).all())
            judge_loss(r,y).backward()
            self.assertIsNone(model.head.weight.grad)
            loss_v2(r,y).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
