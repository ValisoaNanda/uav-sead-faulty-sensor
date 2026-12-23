"""Sensor-Group Network (SGN) vs Random Forest on UAV-SEAD conversion v2.

Development: 4-fold CV over flight groups 0-3 (fold k = group k is the test part).
Final:       train on groups 0-3, test ONCE on the locked group 4   (--fold final).
Every fold is saved in results/<run>/ as soon as it finishes; finished folds are skipped.

  python sgn.py --config rf   --fold 0
  python sgn.py --config full --fold final
"""
import argparse, json, os, sys, time, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sead_data import load_cached, Winsorizer, CLASSES, RS, LOCKED
warnings.filterwarnings('ignore')

ap = argparse.ArgumentParser()
ap.add_argument('--csv', default='sead_windows_v2.csv.gz')
ap.add_argument('--config', default='full', choices=['rf', 'full', 'no_mask', 'no_temporal', 'no_noisy'])
ap.add_argument('--fold', default='0', help='0, 1, 2, 3 (development) or final (locked group)')
ap.add_argument('--nseed', type=int, default=2)
ap.add_argument('--max_ep', type=int, default=40)
ap.add_argument('--patience', type=int, default=6)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--out', default='results')
ap.add_argument('--rep', type=int, default=None, help='final evaluation: repetition with fresh random splits over all flights')
A = ap.parse_args()
if A.rep is not None: A.out = os.path.join('results_final', f'rep{A.rep}')
odir = os.path.join(A.out, A.config); os.makedirs(odir, exist_ok=True)
ofile = os.path.join(odir, f'fold_{A.fold}.npz')
if os.path.exists(ofile): print('already done:', ofile); sys.exit(0)
torch.set_num_threads(os.cpu_count() or 2)
BAND, NORMAL_IN_ANOM_W = 3, 0.5

t_start = time.time()
df, NUM, CAT, fl_cls, group_of = load_cached(A.csv)
y5 = df['y'].map({c: i for i, c in enumerate(CLASSES)}).values
win = df['win'].values
idx_f = df.groupby('flight').indices
flights = np.array(list(idx_f)); fg = np.array([group_of[f] for f in flights]); fc = np.array([fl_cls[f] for f in flights])
NAV = df['nav_state'].values
print(f'{len(df)} rows, {len(flights)} flights, {len(NUM)} numeric features ({time.time()-t_start:.0f}s)', flush=True)

# ---------------- flights for this fold ----------------
if A.rep is not None:   # fresh 5-fold split over ALL flights, different seed per repetition
    k = int(A.fold); split = np.zeros(len(flights), int)
    for j, (_, v) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=1000 + A.rep).split(flights, fc, groups=flights)):
        split[v] = j
    tr_all, te = flights[split != k], flights[split == k]; seed_base = 10 + 10 * A.rep + k
elif A.fold == 'final':
    tr_all, te = flights[fg != LOCKED], flights[fg == LOCKED]; seed_base = 99
else:
    k = int(A.fold); dev = fg != LOCKED
    tr_all, te = flights[dev & (fg != k)], flights[dev & (fg == k)]; seed_base = k
cls_tr = np.array([fl_cls[f] for f in tr_all])
_, iv = next(StratifiedGroupKFold(7, shuffle=True, random_state=RS + seed_base).split(tr_all, cls_tr, groups=tr_all))
va_fl = tr_all[iv]; tr_fl = np.setdiff1d(tr_all, va_fl)
rows = lambda fl: np.concatenate([idx_f[f] for f in fl])
tr_rows, va_rows, te_rows = rows(tr_fl), rows(va_fl), rows(te)

# ---------------- sensor groups (by feature name) ----------------
RULES = [('vision', ['ev_res', 'ev_z']), ('gps', ['sats', 'fix', 'gps_']), ('baro', ['baro']),
         ('range', ['range', 'dist_bottom', 'hagl']), ('innov', ['innov_']),
         ('tracking', ['track_err']),
         ('power', ['motor', 'curr', 'volt', 'ctl_', 'thrust']),
         ('imu', ['ax_', 'ay_', 'az_', 'rel_az', 'gx_', 'gy_', 'gz_', 'acc_', 'gyro_', 'vibe']),
         ('motion', ['roll_', 'pitch_', 'tilt', 'vx_', 'vy_', 'vz_', 'z_std', 'speed', 'alt']),
         ('ekf', ['eph', 'epv', '_tr', 'jump_x', 'jump_y', 'jump_z', 'landed', 'valid', 'resets', 'flags'])]
GROUPS = {g: [] for g, _ in RULES}; other = []
for c in NUM:
    if c.startswith('has_'): continue                   # presence is handled by the mask
    for g, keys in RULES:
        if any(k in c for k in keys): GROUPS[g].append(c); break
    else: other.append(c)
if other: GROUPS['other'] = other
GROUPS = {g: c for g, c in GROUPS.items() if c}
GNAMES = list(GROUPS); COLS = sum(GROUPS.values(), [])
gslices, s = [], 0
for g in GNAMES: gslices.append(slice(s, s + len(GROUPS[g]))); s += len(GROUPS[g])
Xraw = df[COLS].to_numpy(np.float32)
PRES = np.stack([~np.isnan(Xraw[:, sl]).all(1) for sl in gslices], 1)
print('groups:', {g: len(c) for g, c in GROUPS.items()}, flush=True)

# ---------------- loss weights: edge band and unmarked seconds ----------------
band = np.zeros(len(df), bool)
for f, ii in idx_f.items():
    lab, w = y5[ii], win[ii]; i = 0
    while i < len(ii):
        if lab[i] > 0:
            j = i
            while j + 1 < len(ii) and lab[j + 1] == lab[i] and w[j + 1] - w[j] == 1: j += 1
            band[ii[((w >= w[i] - BAND) & (w < w[i] + BAND)) | ((w > w[j] - BAND) & (w <= w[j] + BAND))]] = True
            i = j + 1
        else: i += 1
anom_fl = df['flight'].map(lambda f: fl_cls[f] != 'Normal').values
w_det = np.ones(len(df), np.float32)
if A.config != 'no_noisy':
    w_det[band] = 0.0; w_det[(y5 == 0) & anom_fl & ~band] = NORMAL_IN_ANOM_W


def macro(a, b): return f1_score(a, b, average='macro', labels=range(5))
def decide(p, q, t): return np.where(p >= t, 1 + q.argmax(1), 0)
def best_thr(yt, p, q):
    c = np.unique(np.quantile(p, np.linspace(0.5, 0.995, 80))); sc = [macro(yt, decide(p, q, t)) for t in c]
    return float(c[int(np.argmax(sc))]), float(max(sc))

# ---------------- network ----------------
class Prep:
    def fit(self, X, nav):
        self.lo, self.hi = np.nanquantile(X, .005, 0), np.nanquantile(X, .995, 0)
        Xc = np.clip(X, self.lo, self.hi); self.med = np.nanmedian(Xc, 0)
        sc = np.nanquantile(Xc, .75, 0) - np.nanquantile(Xc, .25, 0); sd = np.nanstd(Xc, 0)
        self.sc = np.where(sc > 1e-9, sc, np.where(sd > 1e-9, sd, 1.0))
        vc = pd.Series(nav).value_counts(); self.modes = list(vc[vc >= 50].index); return self
    def transform(self, X, nav):
        Z = np.nan_to_num(np.arcsinh((np.clip(X, self.lo, self.hi) - self.med) / self.sc), nan=0.0).astype(np.float32)
        oh = np.zeros((len(nav), len(self.modes) + 1), np.float32); pos = {m: i for i, m in enumerate(self.modes)}
        for r, v in enumerate(nav): oh[r, pos.get(v, len(self.modes))] = 1
        return Z, oh


class SGN(nn.Module):
    def __init__(self, n_nav, d=32, h=64, temporal=True, use_mask=True, drop=0.2):
        super().__init__()
        self.temporal, self.use_mask = temporal, use_mask
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(sl.stop - sl.start, d), nn.GELU(), nn.Linear(d, d)) for sl in gslices])
        self.gemb = nn.Parameter(torch.randn(len(gslices) + 1, d) * 0.1); self.nav = nn.Linear(n_nav, d)
        self.attn = nn.MultiheadAttention(d, 4, dropout=drop, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.q = nn.Parameter(torch.randn(d) * 0.1)
        self.gru = nn.GRU(d, h, batch_first=True) if temporal else None
        fd = d + (h if temporal else 0); self.drop = nn.Dropout(drop)
        self.det = nn.Sequential(nn.Linear(fd, 32), nn.GELU(), nn.Linear(32, 1))
        self.typ = nn.Sequential(nn.Linear(fd, 32), nn.GELU(), nn.Linear(32, 4))
    def forward(self, x, pres, nav):
        B, T, _ = x.shape
        tok = torch.stack([e(x[..., sl]) for e, sl in zip(self.enc, gslices)] + [self.nav(nav)], 2) + self.gemb
        G1 = tok.shape[2]; tok = tok.reshape(B * T, G1, -1)
        kpm = (torch.cat([~pres, torch.zeros(B, T, 1, dtype=torch.bool)], 2).reshape(B * T, G1) if self.use_mask
               else torch.zeros(B * T, G1, dtype=torch.bool))
        a, _ = self.attn(tok, tok, tok, key_padding_mask=kpm)
        o = self.n1(tok + a); o = self.n2(o + self.ff(o))
        wts = torch.softmax(((o @ self.q) / o.shape[-1] ** 0.5).masked_fill(kpm, -1e9), 1)
        z = (wts.unsqueeze(-1) * o).sum(1).reshape(B, T, -1)
        if self.temporal: z = torch.cat([z, self.gru(z)[0]], -1)
        z = self.drop(z)
        return self.det(z).squeeze(-1), self.typ(z), wts.reshape(B, T, G1)


def batches(fl, bs, rng=None):
    fl = sorted(fl, key=lambda f: len(idx_f[f])); ch = [fl[i:i + bs] for i in range(0, len(fl), bs)]
    if rng is not None: rng.shuffle(ch)
    return ch


def tensorize(chunk, Z, OH):
    L = max(len(idx_f[f]) for f in chunk); B = len(chunk)
    x = np.zeros((B, L, Z.shape[1]), np.float32); nv = np.zeros((B, L, OH.shape[1]), np.float32)
    pr = np.zeros((B, L, len(GNAMES)), bool); m = np.zeros((B, L), bool)
    yy = np.zeros((B, L), int); ww = np.zeros((B, L), np.float32); rws = []
    for b, f in enumerate(chunk):
        ii = idx_f[f]; n = len(ii)
        x[b, :n], nv[b, :n], pr[b, :n], m[b, :n], yy[b, :n], ww[b, :n] = Z[ii], OH[ii], PRES[ii], True, y5[ii], w_det[ii]
        rws.append(ii)
    T = torch.from_numpy
    return T(x), T(pr), T(nv), T(m), T(yy), T(ww), rws


def predict(model, fl, Z, OH):
    model.eval(); p = np.zeros(len(df)); q = np.zeros((len(df), 4)); W = np.zeros((len(df), len(GNAMES) + 1))
    with torch.no_grad():
        for ch in batches(fl, 32):
            x, pr, nv, m, _, _, rws = tensorize(ch, Z, OH)
            d, t, w = model(x, pr, nv)
            d, t, w = torch.sigmoid(d).numpy(), torch.softmax(t, -1).numpy(), w.numpy()
            for b, ii in enumerate(rws): n = len(ii); p[ii], q[ii], W[ii] = d[b, :n], t[b, :n], w[b, :n]
    return p, q, W


def train(Z, OH, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = SGN(OH.shape[1], temporal=A.config != 'no_temporal', use_mask=A.config != 'no_mask')
    opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-3)
    npos = (y5[tr_rows] > 0).sum(); pos_w = torch.tensor(float(min((len(tr_rows) - npos) / npos, 10.0)))
    cnt = np.bincount(y5[tr_rows][y5[tr_rows] > 0] - 1, minlength=4)
    cls_w = torch.tensor(npos / (4 * np.maximum(cnt, 1)), dtype=torch.float32)
    best, state, bad, ep = -1, None, 0, 0
    for ep in range(A.max_ep):
        t1 = time.time(); model.train()
        for ch in batches(tr_fl, 16, rng):
            x, pr, nv, m, yy, ww, _ = tensorize(ch, Z, OH)
            d, t, _ = model(x, pr, nv)
            ld = F.binary_cross_entropy_with_logits(d, (yy > 0).float(), weight=ww * m, pos_weight=pos_w,
                                                    reduction='sum') / (m.sum() + 1e-9)
            am = (yy > 0) & m
            lt = F.cross_entropy(t[am], yy[am] - 1, weight=cls_w) if am.any() else torch.tensor(0.0)
            opt.zero_grad(); (ld + lt).backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        p, q, _ = predict(model, va_fl, Z, OH); _, sc = best_thr(y5[va_rows], p[va_rows], q[va_rows])
        if sc > best: best, state, bad = sc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else: bad += 1
        print(f'    seed {seed} epoch {ep + 1}: val macro-F1 {sc:.3f} (best {best:.3f})  {time.time()-t1:.0f}s', flush=True)
        if bad >= A.patience: break
    model.load_state_dict(state); return model, ep + 1


# ---------------- run ----------------
t0 = time.time()
P = np.zeros(len(df)); Q = np.zeros((len(df), 4)); W = np.zeros((len(df), len(GNAMES) + 1)); eps = None
if A.config == 'rf':
    rf = Pipeline([('prep', ColumnTransformer([
        ('num', Pipeline([('clip', Winsorizer()), ('imp', SimpleImputer(strategy='median', add_indicator=True))]), NUM),
        ('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=50, sparse_output=False), CAT)])),
        ('clf', RandomForestClassifier(n_estimators=150, max_depth=14, max_features=0.2, max_samples=0.5,
                                       class_weight='balanced', n_jobs=-1, random_state=RS))])
    rf.fit(df.iloc[tr_rows][NUM + CAT], y5[tr_rows])
    for r in (va_rows, te_rows):
        Pr = rf.predict_proba(df.iloc[r][NUM + CAT]); P[r] = 1 - Pr[:, 0]; Q[r] = Pr[:, 1:] / (Pr[:, 1:].sum(1, keepdims=True) + 1e-12)
else:
    prep = Prep().fit(Xraw[tr_rows], NAV[tr_rows]); Z, OH = prep.transform(Xraw, NAV); eps = []
    for sd in range(A.nseed):
        model, e = train(Z, OH, 1000 * seed_base + sd); eps.append(e)
        for fl in (va_fl, te):
            p, q, w = predict(model, fl, Z, OH); r = rows(fl)
            P[r] += p[r] / A.nseed; Q[r] += q[r] / A.nseed; W[r] += w[r] / A.nseed
thr, vsc = best_thr(y5[va_rows], P[va_rows], Q[va_rows])
pred = decide(P[te_rows], Q[te_rows], thr)
info = dict(config=A.config, fold=A.fold, thr=thr, val_macroF1=vsc, epochs=eps, test_macroF1=macro(y5[te_rows], pred),
            minutes=round((time.time() - t0) / 60, 1), groups={g: len(c) for g, c in GROUPS.items()})
np.savez_compressed(ofile, va_rows=va_rows, te_rows=te_rows, P_va=P[va_rows], Q_va=Q[va_rows], P_te=P[te_rows],
                    Q_te=Q[te_rows], W_te=W[te_rows], thr=thr, info=json.dumps(info), gnames=np.array(GNAMES + ['context']))
print('DONE', json.dumps(info), flush=True)
