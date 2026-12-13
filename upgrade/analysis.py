"""Risk-controlled analysis of two-resolution polyp segmentation from saved per-frame scores.

Works on any per-frame CSV in the release schema
    id, group, truth, lo, hi, pklo, pkhi, area1, area2, tp1, tp2
(one file per dataset/model/seed, as written by src/transfer.py or upgrade/scores.py).
No network, no GPU and no images are needed.

Analyses
  1. Image-level detection AUROC of each score (positive vs negative frames).
  2. Dice-versus-alarm operating characteristic for single-scale and cascade policies,
     and Dice at matched alarm rates with a group bootstrap that re-selects the
     threshold inside every replicate.
  3. Multi-risk Learn-then-Test (LTT) calibration of (g, t) on held-out groups:
     controls the negative-frame alarm rate and the missed-recovery rate with
     fixed-sequence testing, then evaluates on the held-out groups.
  4. Calibration-noise analysis: spread of the threshold and of external Dice
     when the 50 normal-cecum calibration frames are resampled.

Usage
  python upgrade/analysis.py --scores results/transfer --dataset PolypGen \
      --models v3 lraspp --seeds 7 17 27 --out runs/upgrade_analysis
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import roc_auc_score

TARGETS = (0.01, 0.02, 0.03, 0.05, 0.075, 0.10)
T_GRID = np.linspace(-2, 20, 441)          # threshold grid for operating curves
T_LTT = np.round(np.arange(0, 20.01, 0.25), 2)
G_LTT = (-np.inf, -4, -2, 0, 2, 4)


# ----------------------------------------------------------------------------- data
def load(scores, dataset, model, seed):
    d = pd.read_csv(Path(scores) / f'{dataset}_{model}_{seed}.csv')
    ids = d.id.astype(str)
    # drop frames whose identifier says positive but whose mask is empty (label conflict, 126 in PolypGen)
    keep = (d.truth > 0) | ~ids.str.startswith('positive')
    d = d[keep].reset_index(drop=True).copy()
    d['pos'] = d.truth > 0
    d['d1'] = 2 * d.tp1 / np.maximum(d.area1 + d.truth, 1)
    d['d2'] = 2 * d.tp2 / np.maximum(d.area2 + d.truth, 1)
    return d


def macs(scores, model):
    c = pd.read_csv(Path(scores) / f'{model}_cost.csv')
    return c.mac.iloc[0] / 1e6, c.mac.iloc[1] / 1e6


# ----------------------------------------------------------------------------- policies
def evaluate(d, kind, t, g, cost):
    """kind: low | high | cascade. Cascade: accept low if a>t; stop empty if a<=g; else retry."""
    a, b = d.lo.values, d.hi.values
    if kind == 'low':
        ch, go, mac = np.where(a > t, 1, 0), np.zeros(len(a), bool), np.full(len(a), cost[0])
    elif kind == 'high':
        ch, go, mac = np.where(b > t, 2, 0), np.zeros(len(a), bool), np.full(len(a), cost[1])
    else:
        go = (a <= t) & (a > g)
        ch = np.where(a > t, 1, np.where(go & (b > t), 2, 0))
        mac = cost[0] + go * cost[1]
    dice = np.choose(ch, [np.zeros(len(a)), d.d1.values, d.d2.values])
    flag = np.choose(ch, [np.zeros(len(a)), d.area1.values, d.area2.values]) > 0
    pos = d.pos.values
    missed = ((a <= g) & (a <= t) & (b > t) & (d.tp2.values > 0))[pos] if kind == 'cascade' else np.zeros(pos.sum(), bool)
    return dict(dice=dice[pos].mean(), alarm=flag[~pos].mean(), retry=go.mean(), mac=mac.mean(),
                dvec=dice, fvec=flag, go=go, missed=missed)


def name(kind, g):
    if kind != 'cascade':
        return kind
    return 'full cascade' if not np.isfinite(g) else f'gated g={g:g}'


# ----------------------------------------------------------------------------- 2. matched alarm
def matched_alarm(D, cost, B=2000, seed=2026):
    fams = [('high', None), ('low', None), ('cascade', -np.inf), ('cascade', -2), ('cascade', 0), ('cascade', 2)]
    groups = np.array(sorted(next(iter(D.values())).group.unique()))
    gi = {g: i for i, g in enumerate(groups)}
    cnt = np.random.default_rng(seed).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=B)
    point, boot = [], {}
    for (m, s), d in D.items():
        pos = d.pos.values
        wp = cnt[:, [gi[x] for x in d.group.values[pos]]].astype(float)
        wn = cnt[:, [gi[x] for x in d.group.values[~pos]]].astype(float)
        for k, g in fams:
            ev = [evaluate(d, k, t, g, cost[m]) for t in T_GRID]
            Dm = np.array([e['dvec'][pos] for e in ev]); Am = np.array([e['fvec'][~pos] for e in ev], float)
            dice, alarm, mac = Dm.mean(1), Am.mean(1), np.array([e['mac'] for e in ev])
            db = (Dm @ wp.T) / np.maximum(wp.sum(1), 1); ab = (Am @ wn.T) / np.maximum(wn.sum(1), 1)
            for ti, a in enumerate(TARGETS):
                j = np.where(alarm <= a, dice, -1).argmax()
                point.append(dict(model=m, seed=s, policy=name(k, g), target=a, dice=dice[j], alarm=alarm[j], mac=mac[j], t=T_GRID[j]))
                boot.setdefault((m, name(k, g), a), []).append(np.where(ab <= a, db, -1).max(0))
    point = pd.DataFrame(point)
    tab = point.groupby(['model', 'policy', 'target'])[['dice', 'alarm', 'mac']].mean().reset_index()
    ci = []
    for (m, p, a), reps in boot.items():
        if p == 'high':
            continue
        diff = np.mean(reps, 0) - np.mean(boot[(m, 'high', a)], 0)
        est = tab.query('model==@m and policy==@p and target==@a').dice.iloc[0] - tab.query("model==@m and policy=='high' and target==@a").dice.iloc[0]
        lo, hi = np.quantile(diff, [.025, .975])
        ci.append(dict(model=m, policy=p, versus='high', target=a, delta=est, lo=lo, hi=hi))
    return tab, pd.DataFrame(ci)


# ----------------------------------------------------------------------------- 3. LTT
def ltt_select(cal, kind, cost, alpha, eps, delta, gates):
    """Fixed-sequence LTT along decreasing t within each gate value, Bonferroni across gates.
    Both risks (alarm rate, missed-recovery rate) are non-increasing in t for fixed g <= t,
    so the fixed-sequence procedure controls the family-wise error rate at delta."""
    pos = cal.pos.values
    n_neg, n_pos = (~pos).sum(), pos.sum()
    valid = []
    for g in gates:
        for t in T_LTT[::-1]:
            if kind == 'cascade' and g is not None and g > t:
                continue
            r = evaluate(cal, kind, t, g, cost)
            p_alarm = binom.cdf(int(round(r['alarm'] * n_neg)), n_neg, alpha)
            p_miss = binom.cdf(int(r['missed'].sum()), n_pos, eps) if kind == 'cascade' and np.isfinite(g) else 0.0
            if max(p_alarm, p_miss) <= delta / len(gates):
                valid.append((g, t, r['dice'], r['mac']))
            else:
                break
    if not valid:
        return None
    v = pd.DataFrame(valid, columns=['g', 't', 'dice', 'mac'])
    v = v[v.dice >= v.dice.max() - 0.003]          # near-best Dice, then cheapest
    return v.sort_values(['mac', 't']).iloc[0]


def ltt_crossgroup(D, cost, alpha=0.05, eps=0.01, delta=0.1, reps=5, folds=5):
    variants = [('low only', 'low', [None]), ('high only', 'high', [None]),
                ('full cascade', 'cascade', [-np.inf]), ('gated g=-2', 'cascade', [-2]),
                ('gated g=0', 'cascade', [0]), ('gated g=2', 'cascade', [2]),
                ('gated, g selected by LTT', 'cascade', list(G_LTT))]
    groups = np.array(sorted(next(iter(D.values())).group.unique()))
    out = []
    for rep in range(reps):
        parts = np.array_split(np.random.default_rng(100 + rep).permutation(groups), folds)
        for (m, s), d in D.items():
            for fi, fg in enumerate(parts):
                te = d.group.isin(fg).values
                cal, tst = d[~te], d[te]
                for label, kind, gates in variants:
                    sel = ltt_select(cal, kind, cost[m], alpha, eps, delta, gates)
                    if sel is None:
                        out.append(dict(rep=rep, model=m, seed=s, fold=fi, policy=label, failed=1))
                        continue
                    r = evaluate(tst, kind, sel.t, sel.g, cost[m])
                    out.append(dict(rep=rep, model=m, seed=s, fold=fi, policy=label, failed=0, g=sel.g, t=sel.t,
                                    n_pos=tst.pos.sum(), n_neg=(~tst.pos).sum(),
                                    dice_sum=r['dvec'][tst.pos.values].sum(), alarms=r['fvec'][~tst.pos.values].sum(),
                                    retries=r['go'].sum(), mac_sum=r['mac'] * len(tst), missed=r['missed'].sum(),
                                    fold_alarm=r['alarm']))
    raw = pd.DataFrame(out)
    ok = raw[raw.failed == 0]
    agg = ok.groupby(['model', 'policy']).agg(dice_sum=('dice_sum', 'sum'), n_pos=('n_pos', 'sum'), alarms=('alarms', 'sum'),
                                              n_neg=('n_neg', 'sum'), retries=('retries', 'sum'), mac_sum=('mac_sum', 'sum'),
                                              missed=('missed', 'sum'), mean_t=('t', 'mean'),
                                              folds_over_alpha=('fold_alarm', lambda x: (x > alpha).mean()))
    n = agg.n_pos + agg.n_neg
    summary = pd.DataFrame(dict(dice=agg.dice_sum / agg.n_pos, alarm=agg.alarms / agg.n_neg, retry=agg.retries / n,
                                mac=agg.mac_sum / n, missed_recovery=agg.missed / agg.n_pos, mean_t=agg.mean_t,
                                folds_over_alpha=agg.folds_over_alpha)).reset_index()
    summary.insert(0, 'alpha', alpha)
    return raw, summary


# ----------------------------------------------------------------------------- 4. calibration noise
def calibration_noise(scores, D, cost, n_cal=50, alpha=0.10, B=1000, seed=2026):
    rows = []
    rng = np.random.default_rng(seed)
    for (m, s), d in D.items():
        ce = pd.read_csv(Path(scores) / f'Cecum_{m}_{s}.csv')
        pool = np.maximum(ce.lo.values, np.where(ce.lo.values > -2, ce.hi.values, -np.inf))
        k = int(np.ceil((n_cal + 1) * (1 - alpha)))
        for _ in range(B):
            sub = np.sort(rng.choice(pool, n_cal, replace=True))
            t = max(0.0, sub[k - 1]) if k <= n_cal else np.inf
            r = evaluate(d, 'cascade', t, -2, cost[m])
            rows.append(dict(model=m, seed=s, t=t, dice=r['dice'], alarm=r['alarm']))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scores', default='results/transfer')
    p.add_argument('--dataset', default='PolypGen')
    p.add_argument('--models', nargs='+', default=['v3', 'lraspp'])
    p.add_argument('--seeds', nargs='+', type=int, default=[7, 17, 27])
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    D = {(m, s): load(a.scores, a.dataset, m, s) for m in a.models for s in a.seeds}
    cost = {m: macs(a.scores, m) for m in a.models}
    auc = []
    for (m, s), d in D.items():
        for label, sc in [('a', d.lo), ('b', d.hi), ('max(a,b)', np.maximum(d.lo, d.hi)), ('peak160', d.pklo), ('peak256', d.pkhi)]:
            auc.append(dict(model=m, seed=s, score=label, auroc=roc_auc_score(d.pos, sc)))
    pd.DataFrame(auc).to_csv(out / 'auroc.csv', index=False)
    tab, ci = matched_alarm(D, cost)
    tab.to_csv(out / 'matched_alarm.csv', index=False); ci.to_csv(out / 'matched_alarm_ci.csv', index=False)
    summaries = []
    for alpha in (0.05, 0.10):
        raw, summ = ltt_crossgroup(D, cost, alpha=alpha)
        raw.to_csv(out / f'ltt_folds_alpha{alpha:g}.csv', index=False); summaries.append(summ)
    pd.concat(summaries).to_csv(out / 'ltt_summary.csv', index=False)
    if all((Path(a.scores) / f'Cecum_{m}_{s}.csv').exists() for m, s in D):
        calibration_noise(a.scores, D, cost).to_csv(out / 'calibration_noise.csv', index=False)
    print('written to', out)


if __name__ == '__main__':
    main()
