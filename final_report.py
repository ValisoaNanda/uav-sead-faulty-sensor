"""Final evaluation report: repeated 5-fold CV over all flights with fresh splits (results_final/rep*/).
Everything here was fixed on 16 Dec 2026 before these runs:
  main metric   share of anomaly events detected at 1, 2, 5 false alarms per hour of normal flight
  combination   mean of validation percentiles of RF, SGN and the consistency detector (10-s mean score)
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sead_data import load_cached, CLASSES
from events import prepare, at_rate, type_accuracy
ap = argparse.ArgumentParser(); ap.add_argument('--csv', default='sead_windows_v2.csv.gz'); A = ap.parse_args()
df, NUM, CAT, fl, _ = load_cached(A.csv)
y5 = df['y'].map({c: i for i, c in enumerate(CLASSES)}).values; flt = df['flight'].values; win = df['win'].values
sig = df['anom_signals'].fillna('').values
normal = set(fl[fl == 'Normal'].index)
def vpct(val, test): v = np.sort(val); return np.searchsorted(v, test, side='right') / len(v)
NAMES = ['RF', 'SGN', 'consistency detector alone', 'RF + SGN (average)', 'RF + SGN + consistency (combination)']
per_rep, typ, att, cls_rows = {}, [], [], []
reps = sorted(int(p.split('rep')[-1]) for p in glob.glob('results_final/rep*'))
for r in reps:
    base = f'results_final/rep{r}'
    folds = [k for k in range(5) if all(os.path.exists(f'{base}/{c}/fold_{k}.npz') for c in ['rf', 'full', 'scd'])]
    if len(folds) < 5: print(f'rep {r}: only folds {folds} complete, skipped'); continue
    S = {n: np.full(len(df), np.nan) for n in NAMES}; Qt = np.zeros((len(df), 4)); Zall = None; R = []
    for k in folds:
        a, b, c = (np.load(f'{base}/{m}/fold_{k}.npz') for m in ['rf', 'full', 'scd'])
        te = a['te_rows']; R.append(te); gn = list(c['gnames'])
        S['RF'][te] = a['P_te']; S['SGN'][te] = b['P_te']; S['consistency detector alone'][te] = c['Fte'][:, -1]
        S['RF + SGN (average)'][te] = (a['P_te'] + b['P_te']) / 2
        S['RF + SGN + consistency (combination)'][te] = (vpct(a['P_va'], a['P_te']) + vpct(b['P_va'], b['P_te']) +
                                                       vpct(c['Fva'][:, -1], c['Fte'][:, -1])) / 3
        Qt[te] = (a['Q_te'] + b['Q_te']) / 2
        Zte = c['Zte']
        if Zall is None: Zall = np.full((len(df), Zte.shape[1]), np.nan, np.float32)
        Zall[te] = Zte
    G = prepare(np.concatenate(R), flt, win, y5, normal)
    per_rep[r] = {}
    for n in NAMES:
        res, curve = at_rate(G, S[n]); per_rep[r][n] = res
        if n in ('RF + SGN (average)', 'RF + SGN + consistency (combination)'):
            ok = curve[curve[:, 0] <= 2]; t = ok[np.argmax(ok[:, 1]), 2]
            alarm = S[n] >= t; pt = 1 + Qt.argmax(1)
            acc, ne = type_accuracy(G, alarm, pt); typ.append((r, n, acc, ne))
            for g in G:   # detection per class at 2 FA/h
                for idx, cl in g['events']: cls_rows.append((r, n, CLASSES[cl], bool(alarm[g['r'][idx]].any())))
    # attribution on anomaly seconds
    rows = np.concatenate(R); rows = rows[y5[rows] > 0]
    Z = Zall[rows]; Zf = np.where(np.isnan(Z), -np.inf, Z); top = np.array(gn)[Zf.argmax(1)]
    for i, row in enumerate(rows):
        c, s = CLASSES[y5[row]], sig[row]
        if 'Actuator' in s or 'Thrust' in s or 'Battery' in s: e = {'power'}
        elif 'Vibration' in s or 'Acceleration' in s or 'Roll Rate' in s: e = {'imu'}
        elif 'Magnetometer' in s: e = {'ekf'}
        else: e = {'Global Position': {'gps'}, 'External Position': {'vision'}, 'Altitude': {'range', 'baro', 'innov'},
                   'Mechanical': {'power'}}[c]
        pres = ~np.isnan(Z[i]); chance = len(e & set(np.array(gn)[pres])) / max(pres.sum(), 1)
        att.append((r, c, top[i] in e, chance, top[i]))

L = ['# Final evaluation: repeated 5-fold CV over all flights (fresh splits)', '',
     f'Repetitions completed: {list(per_rep)}', '',
     '## Events detected at a fixed false-alarm rate (mean over repetitions; each repetition in brackets)', '',
     '| detector | 1 per hour | 2 per hour | 5 per hour |', '|---|---|---|---|']
for n in NAMES:
    cells = []
    for T in (1, 2, 5):
        v = [per_rep[r][n][T] for r in per_rep]
        cells.append(f'{np.mean(v):.2f} [' + ', '.join(f'{x:.2f}' for x in v) + ']')
    L.append(f'| {n} | ' + ' | '.join(cells) + ' |')
C = pd.DataFrame(cls_rows, columns=['rep', 'detector', 'class', 'det'])
if len(C):
    L += ['', '## Detection per class at 2 false alarms per hour', '', '| detector | ' + ' | '.join(CLASSES[1:]) + ' |', '|---|---|---|---|---|']
    for n, g in C.groupby('detector'):
        L.append(f'| {n} | ' + ' | '.join(f"{g[g['class'] == c].det.mean():.2f}" for c in CLASSES[1:]) + ' |')
T_ = pd.DataFrame(typ, columns=['rep', 'detector', 'acc', 'n'])
if len(T_):
    L += ['', '## Type correct for detected events (alarm threshold at 2 false alarms per hour)', '']
    for n, g in T_.groupby('detector'): L.append(f'- {n}: {g.acc.mean():.2f} (events per repetition: {", ".join(map(str, g.n))})')
At = pd.DataFrame(att, columns=['rep', 'class', 'ok', 'chance', 'top'])
if len(At):
    L += ['', '## Attribution: most unusual sensor group vs the expert evidence (anomaly seconds)', '',
          f'Overall agreement {At.ok.mean():.2f} (chance {At.chance.mean():.2f})', '', '| class | agreement | chance | most frequent top groups |', '|---|---|---|---|']
    for c, g in At.groupby('class'):
        tops = ', '.join(f'{k} {v:.0%}' for k, v in g.top.value_counts(normalize=True).head(3).items())
        L.append(f'| {c} | {g.ok.mean():.2f} | {g.chance.mean():.2f} | {tops} |')
os.makedirs('results_final', exist_ok=True)
open('results_final/final_report.md', 'w').write('\n'.join(L)); print('\n'.join(L))
