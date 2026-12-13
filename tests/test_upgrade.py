"""Rebuild the PVTv2 standard-protocol table (manuscript Table 7) from the released per-frame scores."""
import json, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PVT = ROOT / 'results' / 'pvtv2'
SETS = ('Kvasir', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'CVC-300')
MODELS = {'pvtv2_b2_fpn': 'pvtb2', 'pvtv2_b0_fpn': 'pvtb0'}
SEEDS = (7, 17, 27)

try:
    import numpy as np, pandas as pd
except ImportError:  # pandas is only needed for the upgrade analyses
    pd = None


@unittest.skipIf(pd is None, 'pandas not installed')
class Table7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = json.loads((PVT / 'table7.json').read_text())['rows']
        cls.rows = {r['model']: r for r in rows}

    def test_positive_sets(self):
        for model, tag in MODELS.items():
            for name in SETS:
                for col, side in (('dice1_native', 'low'), ('dice2_native', 'high')):
                    got = np.mean([pd.read_csv(PVT / 'scores' / f'{name}_{tag}_{s}.csv')[col].mean() for s in SEEDS])
                    self.assertAlmostEqual(got, self.rows[model][f'{name}_{side}'], places=9, msg=(model, name, side))

    def test_frame_counts(self):
        counts = {'Kvasir': 100, 'CVC-ClinicDB': 62, 'CVC-ColonDB': 380, 'ETIS-LaribPolypDB': 196, 'CVC-300': 60, 'PolypGen': 1608}
        for name, n in counts.items():
            for tag in MODELS.values():
                for s in SEEDS:
                    self.assertEqual(len(pd.read_csv(PVT / 'scores' / f'{name}_{tag}_{s}.csv')), n, (name, tag, s))

    def test_polypgen_matched_alarm(self):
        sys.path.insert(0, str(ROOT / 'upgrade'))
        import analysis
        for model, tag in MODELS.items():
            D = {(tag, s): analysis.load(PVT / 'scores', 'PolypGen', tag, s) for s in SEEDS}
            tab, _ = analysis.matched_alarm(D, {tag: analysis.macs(PVT / 'scores', tag)}, B=2)
            t5 = tab.query('target == 0.05').set_index('policy')
            for policy in ('low', 'high', 'gated g=0', 'full cascade'):
                self.assertAlmostEqual(t5.loc[policy, 'dice'], self.rows[model][f'polypgen_dice5_{policy}'], places=9)
                self.assertAlmostEqual(t5.loc[policy, 'mac'], self.rows[model][f'mmac5_{policy}'], places=6)


if __name__ == '__main__':
    unittest.main()
