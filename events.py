"""Event-level evaluation, fixed BEFORE building the new detector (16 Dec 2026).

An anomaly event = a run of consecutive seconds with the same expert label.
  detected        : at least one alarm second within [start - 3 s, end + 3 s]
  false alarms    : alarm episodes (runs of alarm seconds) on NORMAL flights, per hour of normal flight
  main metric     : share of events detected at 1, 2 and 5 false alarms per hour
  diagnosis       : for detected events, the most frequent predicted type inside the event window
"""
import numpy as np, pandas as pd

TARGETS = (1, 2, 5)


def prepare(rows, flight, win, y5, normal_flights):
    """Pre-compute event windows and normal-flight layout for a set of evaluated rows."""
    D = pd.DataFrame({'r': rows, 'f': flight[rows], 'w': win[rows], 'y': y5[rows]}).sort_values(['f', 'w'])
    groups = []
    for f, g in D.groupby('f', sort=False):
        w, y, r = g.w.values, g.y.values, g.r.values
        ev = []; i = 0
        while i < len(y):
            if y[i] > 0:
                j = i
                while j + 1 < len(y) and y[j + 1] == y[i] and w[j + 1] - w[j] == 1: j += 1
                ev.append((np.where((w >= w[i] - 3) & (w <= w[j] + 3))[0], y[i])); i = j + 1
            else: i += 1
        groups.append(dict(r=r, normal=f in normal_flights, events=ev))
    return groups


def at_rate(groups, score, n_thr=200):
    """score: array over ALL rows (indexed by row id). Returns {target: detection share} and the curve."""
    allv = np.concatenate([score[g['r']] for g in groups])
    ts = np.unique(np.quantile(allv, np.linspace(0.70, 0.9999, n_thr)))
    ns = sum(len(g['r']) for g in groups if g['normal'])
    ne = sum(len(g['events']) for g in groups)
    curve = []
    for t in ts:
        fa = nd = 0
        for g in groups:
            a = score[g['r']] >= t
            if g['normal']: fa += int(a[0]) + int((a[1:] & ~a[:-1]).sum())
            for idx, _ in g['events']: nd += bool(a[idx].any())
        curve.append((fa / (ns / 3600), nd / ne, t))
    curve = np.array(curve)
    res = {}
    for T in TARGETS:
        ok = curve[curve[:, 0] <= T]
        res[T] = float(ok[:, 1].max()) if len(ok) else 0.0
    return res, curve


def type_accuracy(groups, alarm, pred_type):
    """alarm: bool over rows; pred_type: 1..4 over rows. Accuracy of the majority type in detected events."""
    ok = n = 0
    for g in groups:
        for idx, c in g['events']:
            rr = g['r'][idx]; a = alarm[rr]
            if a.any():
                n += 1; ok += int(np.bincount(pred_type[rr][a], minlength=5).argmax() == c)
    return ok / max(n, 1), n
