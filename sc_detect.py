"""Sensor-consistency detector: masked sensor-group prediction learned on NORMAL flights only.

For one development fold k (0-3):
  1. train on the normal flights of the training part: hide one sensor group, predict it from the others
  2. for every second of validation/test flights, hide each group in turn -> prediction error per group
  3. normalise each group's error by its spread on normal validation flights (robust z-score)
  4. detector scores: unsupervised (largest group z) and stacked with the RF / SGN probabilities
Saves results/scd/fold_k.npz. Uses the same flights as results/rf and results/full.
"""
import sys, os, time, json
import numpy as np, pandas as pd
import torch, torch.nn as nn, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sead_data import load_cached, CLASSES, LOCKED
torch.set_num_threads(os.cpu_count() or 2)

import argparse
ap = argparse.ArgumentParser(); ap.add_argument('fold'); ap.add_argument('epochs', nargs='?', type=int, default=25)
ap.add_argument('--rep', type=int, default=None); ap.add_argument('--csv', default='sead_windows_v2.csv.gz')
A = ap.parse_args(); K, EPOCHS = A.fold, A.epochs
BASE = os.path.join('results_final', f'rep{A.rep}') if A.rep is not None else 'results'
os.makedirs(os.path.join(BASE, 'scd'), exist_ok=True)
OUTF = os.path.join(BASE, 'scd', f'fold_{K}.npz')
if os.path.exists(OUTF): print('already done:', OUTF); sys.exit(0)
t0 = time.time()
df, NUM, CAT, fl_cls, group_of = load_cached(A.csv)
y5 = df['y'].map({c: i for i, c in enumerate(CLASSES)}).values
flt = df['flight'].values; win = df['win'].values
idx_f = df.groupby('flight').indices

RULES = [('vision', ['ev_res', 'ev_z']), ('gps', ['sats', 'fix', 'gps_']), ('baro', ['baro']),
         ('range', ['range', 'dist_bottom', 'hagl']), ('innov', ['innov_']), ('tracking', ['track_err']),
         ('power', ['motor', 'curr', 'volt', 'ctl_', 'thrust']),
         ('imu', ['ax_', 'ay_', 'az_', 'rel_az', 'gx_', 'gy_', 'gz_', 'acc_', 'gyro_', 'vibe']),
         ('motion', ['roll_', 'pitch_', 'tilt', 'vx_', 'vy_', 'vz_', 'z_std', 'speed', 'alt']),
         ('ekf', ['eph', 'epv', '_tr', 'jump_x', 'jump_y', 'jump_z', 'landed', 'valid', 'resets', 'flags'])]
GROUPS = {g: [] for g, _ in RULES}
for c in NUM:
    if c.startswith('has_'): continue
    for g, keys in RULES:
        if any(k in c for k in keys): GROUPS[g].append(c); break
GROUPS = {g: c for g, c in GROUPS.items() if c}
GN = list(GROUPS); COLS = sum(GROUPS.values(), [])
SL, s = [], 0
for g in GN: SL.append(slice(s, s + len(GROUPS[g]))); s += len(GROUPS[g])
X = df[COLS].to_numpy(np.float32); FP = ~np.isnan(X)                       # feature present
GP = np.stack([FP[:, sl].any(1) for sl in SL], 1)                          # group present

rf = np.load(os.path.join(BASE, 'rf', f'fold_{K}.npz'))
va_rows, te_rows = rf['va_rows'], rf['te_rows']
va_fl, te_fl = set(flt[va_rows]), set(flt[te_rows])
dev_fl = [f for f in idx_f if group_of[f] != LOCKED] if A.rep is None else list(idx_f)
tr_fl = [f for f in dev_fl if f not in va_fl and f not in te_fl]
pre_rows = np.concatenate([idx_f[f] for f in tr_fl if fl_cls[f] == 'Normal'])
print(f'fold {K}: pretrain on {len(pre_rows)} normal seconds from {sum(fl_cls[f]=="Normal" for f in tr_fl)} flights', flush=True)

# robust scaling fitted on the pretraining rows
Xp = X[pre_rows]
lo, hi = np.nanquantile(Xp, .005, 0), np.nanquantile(Xp, .995, 0)
Xc = np.clip(Xp, lo, hi); med = np.nanmedian(Xc, 0)
iqr = np.nanquantile(Xc, .75, 0) - np.nanquantile(Xc, .25, 0); sd = np.nanstd(Xc, 0)
scl = np.where(iqr > 1e-9, iqr, np.where(sd > 1e-9, sd, 1.0))
Z = np.nan_to_num(np.arcsinh((np.clip(X, lo, hi) - med) / scl), nan=0.0).astype(np.float32)


class MaskedGroupNet(nn.Module):
    def __init__(self, d=64, layers=2):
        super().__init__()
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(sl.stop - sl.start, d), nn.GELU(), nn.Linear(d, d)) for sl in SL])
        self.gemb = nn.Parameter(torch.randn(len(SL), d) * 0.1)
        self.mask_tok = nn.Parameter(torch.zeros(d))
        lay = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True)
        self.tf = nn.TransformerEncoder(lay, layers)
        self.dec = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, sl.stop - sl.start)) for sl in SL])

    def forward(self, z, gpres, hide):
        """z (B,F) scaled inputs, gpres (B,G) group present, hide (B,) index of the hidden group."""
        tok = torch.stack([e(z[:, sl]) for e, sl in zip(self.enc, SL)], 1)        # B,G,d
        hmask = torch.nn.functional.one_hot(hide, len(SL)).bool()
        tok = torch.where(hmask.unsqueeze(-1), self.mask_tok.expand_as(tok), tok) + self.gemb
        kpm = ~gpres & ~hmask                                                    # absent groups are ignored
        o = self.tf(tok, src_key_padding_mask=kpm)
        return o


def group_loss(model, o, zt, fp, hide):
    loss, n = 0.0, 0
    for gi, sl in enumerate(SL):
        m = hide == gi
        if m.any():
            pred = model.dec[gi](o[m, gi]); tgt = zt[m][:, sl]; w = fp[m][:, sl].float()
            loss = loss + (((pred - tgt) ** 2) * w).sum(); n += w.sum()
    return loss / (n + 1e-9)


seed = int(K) if A.rep is None else 10 + 10 * A.rep + int(K)
torch.manual_seed(seed); rng = np.random.default_rng(seed)
model = MaskedGroupNet()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
Zt, FPt, GPt = torch.from_numpy(Z), torch.from_numpy(FP), torch.from_numpy(GP)
for ep in range(EPOCHS):
    model.train(); perm = rng.permutation(pre_rows); tot = 0; t1 = time.time()
    for i in range(0, len(perm), 1024):
        b = perm[i:i + 1024]; gp = GP[b]
        # hide one present group per row, chosen at random
        hide = np.array([rng.choice(np.where(r)[0]) for r in gp])
        zb = Zt[b].clone(); hb = torch.from_numpy(hide)
        o = model(zb, GPt[b], hb)
        loss = group_loss(model, o, Zt[b], FPt[b], hb)
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(b)
    print(f'  epoch {ep + 1}: loss {tot / len(perm):.4f}  ({time.time() - t1:.0f}s)', flush=True)


@torch.no_grad()
def group_errors(rows):
    model.eval(); E = np.full((len(rows), len(SL)), np.nan, np.float32)
    for i in range(0, len(rows), 4096):
        b = rows[i:i + 4096]
        for gi, sl in enumerate(SL):
            hb = torch.full((len(b),), gi, dtype=torch.long)
            o = model(Zt[b], GPt[b], hb); pred = model.dec[gi](o[:, gi]).numpy()
            w = FP[b][:, sl]; e = ((pred - Z[b][:, sl]) ** 2 * w).sum(1) / np.maximum(w.sum(1), 1)
            e[~GP[b][:, gi]] = np.nan; E[i:i + len(b), gi] = e
    return E


E_va, E_te = group_errors(va_rows), group_errors(te_rows)
# robust z-score per group on normal validation flights
nv = np.array([fl_cls[f] == 'Normal' for f in flt[va_rows]])
mu = np.nanmedian(E_va[nv], 0); sp = np.nanquantile(E_va[nv], .9, 0) - mu; sp = np.where(sp > 1e-9, sp, 1.0)
Zva, Zte = (E_va - mu) / sp, (E_te - mu) / sp


def temporal(rows, Zg):
    """per-row features: group z-scores, max z, and causal 3-s max / 10-s mean of max z."""
    mz = np.nanmax(np.where(np.isnan(Zg), -np.inf, Zg), 1); mz[~np.isfinite(mz)] = 0
    s = pd.DataFrame({'f': flt[rows], 'mz': mz})
    r3 = s.groupby('f', sort=False)['mz'].transform(lambda x: x.rolling(3, min_periods=1).max()).values
    r10 = s.groupby('f', sort=False)['mz'].transform(lambda x: x.rolling(10, min_periods=1).mean()).values
    return np.column_stack([np.nan_to_num(Zg, nan=0.0), mz, r3, r10])


Fva, Fte = temporal(va_rows, Zva), temporal(te_rows, Zte)
np.savez_compressed(OUTF, va_rows=va_rows, te_rows=te_rows, Zva=Zva, Zte=Zte, Fva=Fva, Fte=Fte,
                    gnames=np.array(GN))
print(f'saved fold {K}  ({(time.time() - t0) / 60:.1f} min)', flush=True)
