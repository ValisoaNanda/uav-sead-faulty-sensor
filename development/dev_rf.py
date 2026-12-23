"""Random Forest on the development groups (0-3) of the v2 data. The locked group 4 is not touched."""
import sys, json, time, warnings
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, precision_recall_fscore_support, average_precision_score
from sklearn.base import BaseEstimator, TransformerMixin
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))  # repo root
from sead_data import load, Winsorizer, CLASSES, RS, LOCKED
warnings.filterwarnings('ignore')

CSV = sys.argv[1]
CONFIGS = sys.argv[2].split(',')
t0 = time.time()
df, NUM, CAT, fl_cls, group_of = load(CSV)
dev = df[df['group'] != LOCKED].reset_index(drop=True)
print(f'{len(df)} rows ({len(dev)} dev), {len(NUM)} numeric features  ({time.time()-t0:.0f}s)', flush=True)
y5 = dev['y'].map({c: i for i, c in enumerate(CLASSES)}).values
win = dev['win'].values

V1_NUM = ['ax_mean', 'ax_std', 'ay_mean', 'ay_std', 'az_mean', 'az_std', 'gx_mean', 'gx_std', 'gy_mean', 'gy_std',
          'gz_mean', 'gz_std', 'roll_mean', 'roll_std', 'pitch_mean', 'pitch_std', 'z_std', 'vx_mean', 'vx_std',
          'vy_mean', 'vy_std', 'vz_mean', 'vz_std', 'eph_mean', 'epv_mean', 'dist_bottom_mean', 'xy_valid',
          'motor_mean_mean', 'motor_mean_std', 'motor_spread_mean', 'curr_mean', 'curr_std', 'baro_alt_std',
          'range_std', 'pos_tr_max', 'vel_tr_max', 'hgt_tr_max', 'mag_tr_max', 'vibe0_max', 'vibe1_max', 'vibe2_max',
          'landed_last', 'sats_mean', 'fix_min', 'gps_eph_mean', 'track_err_xy', 'track_err_z', 'ev_res_xy',
          'ev_res_z', 'baro_res', 'range_res', 'alt', 'speed_h', 'tilt', 'acc_vib', 'gyro_vib', 'volt_sag', 'has_ev',
          'has_gps', 'has_range', 'jump_x', 'jump_y', 'jump_z', 'jump_ev_res_xy', 'jump_baro_res', 'jump_range',
          'jump_track_err_xy', 'roll5std_ev_res_xy', 'roll5std_track_err_xy', 'roll5std_track_err_z',
          'roll5std_baro_res', 'roll5std_acc_vib', 'roll5std_motor_spread', 'roll5std_range_res', 'roll5max_pos_tr',
          'roll5max_hgt_tr']
V1_NUM = [c for c in V1_NUM if c in dev.columns]


class RandomImputer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, float); self.v_ = [c[~np.isnan(c)] for c in X.T]; return self
    def transform(self, X):
        X = np.asarray(X, float).copy(); r = np.random.default_rng(0)
        for j, v in enumerate(self.v_):
            m = np.isnan(X[:, j])
            if m.any(): X[m, j] = r.choice(v, m.sum()) if len(v) else 0.0
        return X


def make(num, cat, hide=False):
    imp = RandomImputer() if hide else SimpleImputer(strategy='median', add_indicator=True)
    return Pipeline([('prep', ColumnTransformer([
        ('num', Pipeline([('clip', Winsorizer()), ('imp', imp)]), num),
        ('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=50, sparse_output=False), cat)])),
        ('clf', RandomForestClassifier(n_estimators=150, max_depth=14, max_features=0.2, max_samples=0.5,
                                       class_weight='balanced', n_jobs=2, random_state=RS))])


def macro(a, b): return f1_score(a, b, average='macro', labels=range(5))
def decide(p, q, t): return np.where(p >= t, 1 + q.argmax(1), 0)
def best_thr(yt, p, q):
    c = np.unique(np.quantile(p, np.linspace(0.5, 0.995, 80))); s = [macro(yt, decide(p, q, t)) for t in c]
    return float(c[int(np.argmax(s))])

# +-3 s tolerance zone
idx_f = dev.groupby('flight').indices
zone = np.zeros(len(dev), bool); alt = np.zeros(len(dev), int)
for f, ii in idx_f.items():
    lab, w = y5[ii], win[ii]; i = 0
    while i < len(ii):
        if lab[i] > 0:
            j = i
            while j + 1 < len(ii) and lab[j + 1] == lab[i] and w[j + 1] - w[j] == 1: j += 1
            near = ((w >= w[i] - 3) & (w < w[i] + 3)) | ((w > w[j] - 3) & (w <= w[j] + 3))
            zone[ii[near]] = True; alt[ii[near]] = lab[i]; i = j + 1
        else: i += 1
def tol(yt, yp, m):
    ye = yt.copy(); z = zone[m]; ok = z & ((yp == yt) | (yp == 0) | (yp == alt[m])); ye[ok] = yp[ok]; return macro(ye, yp)

flights = np.array(list(idx_f)); fg = np.array([group_of[f] for f in flights]); fc = np.array([fl_cls[f] for f in flights])
INNOV = [c for c in NUM if 'innov' in c or c.startswith(('ctl_', 'thrust_vs'))]
REL = [c for c in NUM if c.startswith('rel_')]
SETS = {'v1_plus_rel': (V1_NUM + REL, ['nav_state'], False),
        'v3_rel_no_hgtmode': (NUM, ['nav_state'], False),
        'v1_plus_innov': (V1_NUM + [c for c in INNOV if c not in V1_NUM], ['nav_state', 'hgt_mode'], False),'v1_features': (V1_NUM, ['nav_state'], False),
        'v3_features': (NUM, CAT, False),
        'v3_presence_hidden': ([c for c in NUM if not c.startswith('has_')], CAT, True)}
OUT = {}
for name in CONFIGS:
    num, cat, hide = SETS[name]; t1 = time.time()
    P = np.zeros(len(dev)); Q = np.zeros((len(dev), 4)); PRED = np.zeros(len(dev), int); folds = []
    for k in range(4):
        tr_all = flights[(fg != k)]; te = flights[fg == k]
        _, iv = next(StratifiedGroupKFold(7, shuffle=True, random_state=RS + k).split(tr_all, fc[fg != k], groups=tr_all))
        va = tr_all[iv]; tr = np.setdiff1d(tr_all, va)
        rows = lambda fl: np.concatenate([idx_f[f] for f in fl])
        tr_r, va_r, te_r = rows(tr), rows(va), rows(te)
        m = make(num, cat, hide).fit(dev.iloc[tr_r][num + cat], y5[tr_r])
        def pq(r):
            Pr = m.predict_proba(dev.iloc[r][num + cat]); return 1 - Pr[:, 0], Pr[:, 1:] / (Pr[:, 1:].sum(1, keepdims=True) + 1e-12)
        pv, qv = pq(va_r); thr = best_thr(y5[va_r], pv, qv)
        P[te_r], Q[te_r] = pq(te_r); PRED[te_r] = decide(P[te_r], Q[te_r], thr)
        folds.append(dict(macroF1=macro(y5[te_r], PRED[te_r]), tol3=tol(y5[te_r], PRED[te_r], te_r)))
        print(f'  {name} fold {k}: {folds[-1]}  ({time.time()-t1:.0f}s)', flush=True)
    per = precision_recall_fscore_support(y5, PRED, labels=range(5), zero_division=0)
    nd = dev['dropout'].values == 0
    g = dev['has_gps'].values == 1
    OUT[name] = dict(n_features=len(num), macroF1=float(np.mean([f['macroF1'] for f in folds])),
                     macroF1_sd=float(np.std([f['macroF1'] for f in folds])),
                     fold_macroF1=[round(f['macroF1'], 3) for f in folds],
                     tol3=float(np.mean([f['tol3'] for f in folds])),
                     det_auprc=float(average_precision_score(y5 > 0, P)),
                     f1=dict(zip(CLASSES, np.round(per[2], 3).tolist())),
                     recall=dict(zip(CLASSES, np.round(per[1], 3).tolist())),
                     macroF1_without_dropout_seconds=float(macro(y5[nd], PRED[nd])),
                     GP_f1_gps_present=float(precision_recall_fscore_support(y5[g], PRED[g], labels=[3], zero_division=0)[2][0]))
    if name == 'v3_features':
        rf = m.named_steps['clf']; ct = m.named_steps['prep']; imp_ = ct.named_transformers_['num'].named_steps['imp']
        names = list(num) + [f'miss_{num[i]}' for i in imp_.indicator_.features_] + list(ct.named_transformers_['cat'].get_feature_names_out(cat))
        imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
        OUT[name]['top25_importance'] = {k: round(float(v), 4) for k, v in imp.head(25).items()}
    print(name, json.dumps(OUT[name]), flush=True)
json.dump(OUT, open(f'dev_rf_{"_".join(CONFIGS)}.json', 'w'), indent=1)
