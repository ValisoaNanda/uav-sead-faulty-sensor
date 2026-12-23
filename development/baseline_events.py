import sys, json, numpy as np
import os as _os; sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
from sead_data import load_cached, CLASSES
from events import prepare, at_rate
df, NUM, CAT, fl, g = load_cached(sys.argv[1] if len(sys.argv) > 1 else 'sead_windows_v2.csv.gz')
y5 = df.y.map({c: i for i, c in enumerate(CLASSES)}).values; flt = df.flight.values; win = df.win.values
normal = set(fl[fl == 'Normal'].index)
out = {}
for cfg in ['rf', 'full', 'no_mask', 'rf+full']:
    S = np.full(len(df), np.nan); R = []
    for f in range(4):
        if cfg == 'rf+full':
            a = np.load(f'results/rf/fold_{f}.npz'); b = np.load(f'results/full/fold_{f}.npz'); S[a['te_rows']] = (a['P_te'] + b['P_te']) / 2; R.append(a['te_rows'])
        else:
            d = np.load(f'results/{cfg}/fold_{f}.npz'); S[d['te_rows']] = d['P_te']; R.append(d['te_rows'])
    G = prepare(np.concatenate(R), flt, win, y5, normal)
    res, _ = at_rate(G, S); out[cfg] = res; print(cfg, {k: round(v, 3) for k, v in res.items()}, flush=True)
json.dump(out, open('baseline_events_dev.json', 'w'), indent=1)
