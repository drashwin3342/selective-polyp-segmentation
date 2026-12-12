import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from model_v3 import RefinerV3,loss_v3,augment
from model import judge_loss
from study_v3 import summarize


class TestV3(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(27)

    def test_odd_shapes_and_gradients(self):
        m=RefinerV3()
        self.assertLess(sum(p.numel() for p in m.parameters()),2000000)
        x=torch.randn(2,3,65,69)
        y=torch.zeros(2,1,65,69)
        y[0,0,6,6]=1
        r=m(x)
        self.assertEqual(r['proposal'].shape,y.shape)
        self.assertEqual(r['locator'].shape,(2,1,9,9))
        judge_loss(r,y).backward()
        self.assertIsNone(m.locator[-1].weight.grad)
        loss_v3(r,y).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_interventions_do_not_change_base(self):
        m=RefinerV3().eval()
        x=torch.randn(1,3,96,96)
        with torch.no_grad():
            r=m(x,risk_limit=0)
            self.assertTrue(torch.equal(r['base'],r['logits']))
            self.assertTrue(torch.equal(r['base'],m(x,base_only=True)))
            for kw in ({'blank_hint':True},{'hide_locator':True}):
                alt=m(x,**kw)
                self.assertTrue(torch.equal(r['base'],alt['base']))
                self.assertTrue(torch.equal(r['locator'],alt['locator']))

    def test_positive_mask_preserved(self):
        y=torch.zeros(16,1,64,64)
        y[:,0,0,0]=1
        x=y.repeat(1,3,1,1)
        _,v=augment(x,y)
        self.assertTrue((v.sum((1,2,3))>0).all())
        self.assertTrue(((v==0)|(v==1)).all())

    def test_empty_false_positive_is_not_recovery(self):
        row=dict(group='x',area=.01,accepted=1,empty_base=1)
        for p in ['base','always','learned']:
            row.update({p:0,p+'_iou':0,p+'_boundary':0,p+'_tp':0,p+'_gt':1,
                        p+'_negative':99,p+'_fp':int(p!='base')})
        items=list(summarize('test','v2',7,[row],['x']))
        self.assertEqual(items[1]['empty_to_overlap'],0)
        self.assertEqual(items[1]['zero_overlap'],1)
        self.assertAlmostEqual(items[1]['pixel_fpr'],1/99)
