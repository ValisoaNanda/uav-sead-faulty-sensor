"""Development-fold evaluation of the sensor-consistency detector against the fixed baseline."""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from sead_data import load_cached, CLASSES
from events import prepare, at_rate

df, NUM, CAT, fl, g = load_cached(sys.argv[1] if len(sys.argv) > 1 else 'sead_windows_v2.csv.gz')
y5 = df['y'].map({c: i for i, c in enumerate(CLASSES)}).values; flt = df['flight'].values; win = df['win'].values
normal = set(fl[fl == 'Normal'].index)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
pct = lambda v: pd.Series(v).rank(pct=True).values
def vpct(val, test):
    # percentile of each test score within the VALIDATION scores (usable live: no test data needed)
    v = np.sort(val); return np.searchsorted(v, test, side='right') / len(v)

S = {k: np.full(len(df), np.nan) for k in ['rf+full (baseline)', 'unsupervised only (3-s max)', 'unsupervised only (10-s mean)',
                                           'stack rf+full', 'stack rf+full+consistency', 'rank average rf+full+consistency',
                                           'val-rank rf+full', 'val-rank rf+full+consistency', 'val-rank rf+consistency',
                                           'val-rank full+consistency', 'val-rank rf+full+consistency(10s)']}
R = []
for k in range(4):
    a = np.load(f'results/rf/fold_{k}.npz'); b = np.load(f'results/full/fold_{k}.npz'); c = np.load(f'results/scd/fold_{k}.npz')
    assert (a['te_rows'] == c['te_rows']).all() and (a['va_rows'] == c['va_rows']).all()
    va, te = a['va_rows'], a['te_rows']; R.append(te)
    S['rf+full (baseline)'][te] = (a['P_te'] + b['P_te']) / 2
    S['unsupervised only (3-s max)'][te] = c['Fte'][:, -2]
    S['unsupervised only (10-s mean)'][te] = c['Fte'][:, -1]
    yv = (y5[va] > 0).astype(int)
    base_v = np.column_stack([lg(a['P_va']), lg(b['P_va'])]); base_t = np.column_stack([lg(a['P_te']), lg(b['P_te'])])
    m = LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000).fit(base_v, yv)
    S['stack rf+full'][te] = m.predict_proba(base_t)[:, 1]
    Fv, Ft = np.column_stack([base_v, c['Fva']]), np.column_stack([base_t, c['Fte']])
    mu, sd = Fv.mean(0), Fv.std(0) + 1e-9
    m = LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000).fit((Fv - mu) / sd, yv)
    S['stack rf+full+consistency'][te] = m.predict_proba((Ft - mu) / sd)[:, 1]
    S['rank average rf+full+consistency'][te] = (pct(a['P_te']) + pct(b['P_te']) + pct(c['Fte'][:, -2])) / 3
    pr, pf, pc, pc10 = vpct(a['P_va'], a['P_te']), vpct(b['P_va'], b['P_te']), vpct(c['Fva'][:, -2], c['Fte'][:, -2]), vpct(c['Fva'][:, -1], c['Fte'][:, -1])
    S['val-rank rf+full'][te] = (pr + pf) / 2
    S['val-rank rf+full+consistency'][te] = (pr + pf + pc) / 3
    S['val-rank rf+consistency'][te] = (pr + pc) / 2
    S['val-rank full+consistency'][te] = (pf + pc) / 2
    S['val-rank rf+full+consistency(10s)'][te] = (pr + pf + pc10) / 3
G = prepare(np.concatenate(R), flt, win, y5, normal)
out = {}
for name, sc in S.items():
    res, _ = at_rate(G, sc); out[name] = res
    print(f'{name:36s}  ' + '   '.join(f'{T}/h: {v:.3f}' for T, v in res.items()), flush=True)
json.dump(out, open('results/scd/eval_dev.json', 'w'), indent=1)
