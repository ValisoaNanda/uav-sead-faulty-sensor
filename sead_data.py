"""Cleaning, features and flight split for UAV-SEAD conversion v2 (sead_windows_v2.csv.gz).

Split: flights are divided into 5 stratified groups. Group 4 is the LOCKED TEST SET and is only
used once, for the final reported numbers. All development uses groups 0-3 (4-fold CV by flight).
"""
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedGroupKFold

RS = 42
CLASSES = ['Normal', 'Mechanical', 'External Position', 'Global Position', 'Altitude']
LOCKED = 4

# never used as features: identity, labels, setup descriptors (possible shortcuts), absolute positions, counts
ID_COLS = ['flight', 'win', 't_start_us', 'flight_label', 'label', 'anom_signals', 'labels_all', 'n_labels', 'y',
           'hw', 'sys_name', 'px4_version', 'baro_source', 'ev_source', 'innov_source', 'gap_before']
SETUP_COLS = ['cpu_mean', 'cpu_max', 'ram_mean']            # logging / computer load: tied to the recording setup
RAW_ONLY = ['x_mean', 'y_mean', 'z_mean', 'sp_x_mean', 'sp_y_mean', 'sp_z_mean', 'ev_x_mean', 'ev_y_mean',
            'ev_z_mean', 'baro_alt_mean', 'volt_mean', 'remaining_mean', 'arming_state_last', 'nav_state_last',
            'xy_valid_min', 'z_valid_min', 'dist_bottom_valid_min']


def engineer(d):
    d = d.copy(); g = d.groupby('flight', sort=False)
    gap = d['gap_before'] > 0
    d['track_err_xy'] = np.hypot(d['x_mean'] - d['sp_x_mean'], d['y_mean'] - d['sp_y_mean'])
    d['track_err_z'] = d['z_mean'] - d['sp_z_mean']
    d['ev_res_xy'] = np.hypot(d['x_mean'] - d['ev_x_mean'], d['y_mean'] - d['ev_y_mean'])
    d['ev_res_z'] = d['z_mean'] - d['ev_z_mean']
    d['baro_res'] = -d['z_mean'] - d['baro_alt_mean']
    d['baro_res'] = d['baro_res'] - g['baro_res'].transform(lambda s: s.expanding().median())
    d['range_res'] = d['range_mean'] - d['dist_bottom_mean']
    d['alt'] = -d['z_mean']
    d['speed_h'] = np.hypot(d['vx_mean'], d['vy_mean'])
    d['tilt'] = np.hypot(d['roll_mean'], d['pitch_mean'])
    d['acc_vib'] = np.sqrt(d['ax_std'] ** 2 + d['ay_std'] ** 2 + d['az_std'] ** 2)
    d['gyro_vib'] = np.sqrt(d['gx_std'] ** 2 + d['gy_std'] ** 2 + d['gz_std'] ** 2)
    d['acc_range_z'] = d['az_max'] - d['az_min']                               # short spikes within the second
    d['volt_sag'] = g['volt_mean'].transform(lambda s: s.expanding().max()) - d['volt_mean']
    d['thrust_vs_motor'] = d['ctl_thrust_mean'] - d.groupby('flight')['ctl_thrust_mean'].transform(
        lambda s: s.expanding().median())                                      # demand above the flight's usual
    d['xy_valid'] = d['xy_valid_min']; d['z_valid'] = d['z_valid_min']
    d['has_ev'] = d['ev_x_mean'].notna().astype(float)
    d['has_gps'] = d['sats_mean'].notna().astype(float)
    d['has_range'] = d['range_mean'].notna().astype(float)
    d['has_baro'] = d['baro_alt_mean'].notna().astype(float)
    g = d.groupby('flight', sort=False)
    for c in ['x_mean', 'y_mean', 'z_mean', 'ev_res_xy', 'baro_res', 'range_mean', 'track_err_xy', 'innov_pos_z_mean',
              'innov_pos_xy_mean']:
        j = g[c].diff().abs(); j[gap] = np.nan                                  # no jump across a time gap
        d['jump_' + c.replace('_mean', '')] = j
    for c in ['ev_res_xy', 'track_err_xy', 'track_err_z', 'baro_res', 'acc_vib', 'motor_spread_mean', 'range_res',
              'innov_pos_z_mean', 'innov_hagl_mean', 'ctl_thrust_mean']:
        d['roll5std_' + c.replace('_mean', '')] = g[c].transform(lambda s: s.rolling(5, min_periods=2).std())
    for c in ['pos_tr_max', 'vel_tr_max', 'hgt_tr_max', 'hagl_tr_max', 'innov_pos_z_max', 'innov_hagl_max']:
        d['roll5max_' + c.replace('_max', '')] = g[c].transform(lambda s: s.rolling(5, min_periods=1).max())
    for c in ['innov_pos_z_mean', 'innov_hagl_mean', 'hgt_tr_max']:            # slow drift over 30 s
        d['roll30mean_' + c.replace('_mean', '').replace('_max', '')] = g[c].transform(
            lambda s: s.rolling(30, min_periods=5).mean())
    # relative versions: value minus this flight's running median so far (removes setup-specific levels)
    REL = ['eph_mean', 'epv_mean', 'motor_mean_mean', 'motor_spread_mean', 'curr_mean', 'acc_vib', 'gyro_vib',
           'pos_tr_max', 'vel_tr_max', 'hgt_tr_max', 'hagl_tr_max', 'innov_pos_z_mean', 'innov_pos_xy_mean',
           'innov_hagl_mean', 'innov_vel_z_mean', 'ev_res_xy', 'ev_res_z', 'range_res', 'track_err_xy', 'track_err_z',
           'vibe0_max', 'vibe1_max', 'vibe2_max', 'ctl_roll_std', 'ctl_pitch_std', 'ctl_yaw_mean', 'az_mean']
    g = d.groupby('flight', sort=False)
    for c in REL:
        if c in d: d['rel_' + c.replace('_mean', '').replace('_max', '')] = d[c] - g[c].transform(
            lambda s: s.expanding().median())
    d['nav_state'] = d['nav_state_last'].fillna(-1).astype(int).astype(str)
    hm = d['param_EKF2_HGT_MODE'].fillna(d.get('param_EKF2_HGT_REF', np.nan))
    d['hgt_mode'] = hm.fillna(-1).astype(int).astype(str)                     # which sensor the EKF uses for height
    return d


def load(csv, drop_dropouts=False):
    df = pd.read_csv(csv, low_memory=False)
    num = df.select_dtypes('number').columns
    df = df.drop_duplicates(['flight', 'win']).copy()
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    df = df.sort_values(['flight', 'win']).reset_index(drop=True)
    df = df[(df['win'] >= 0) & (df['arming_state_last'] == 2) & (df['n_labels'] <= 1)].copy()
    df['y'] = df['label'].replace({'Unlabelled': 'Normal'})
    df = df[df['y'].isin(CLASSES)].reset_index(drop=True)
    df = engineer(df)
    df['dropout'] = (df['n_imu'] < 150).astype(int)                            # kept for analysis, never a feature
    if drop_dropouts: df = df[df['dropout'] == 0].reset_index(drop=True)
    excl = set(ID_COLS) | set(SETUP_COLS) | set(RAW_ONLY) | {'dropout', 'nav_state', 'hgt_mode'}
    excl |= {c for c in df.columns if c.startswith(('n_', 'param_'))}
    NUM = [c for c in df.columns if c not in excl and pd.api.types.is_numeric_dtype(df[c])]
    NUM = [c for c in NUM if df[c].notna().mean() > 0.02 and df[c].nunique() > 1]
    corr = df[NUM].sample(min(len(df), 40000), random_state=RS).corr(method='spearman')
    upper = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool))
    pairs = upper.stack().loc[lambda s: s.abs() > 0.95]
    NUM = [c for c in NUM if c not in {b for a, b in pairs.index}]
    fl_cls = df.groupby('flight')['y'].agg(
        lambda s: s[s != 'Normal'].mode().iloc[0] if (s != 'Normal').any() else 'Normal')
    ff = fl_cls.reset_index(); ff.columns = ['flight', 'cls']
    group_of = {}
    for k, (_, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=RS).split(
            ff, ff['cls'], groups=ff['flight'])):
        for f in ff['flight'].values[va]: group_of[f] = k
    df['group'] = df['flight'].map(group_of)
    return df, NUM, ['nav_state'], fl_cls, group_of   # hgt_mode is linked to the campaign: analysis only


class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, lo=0.005, hi=0.995): self.lo, self.hi = lo, hi
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lo, axis=0); self.hi_ = np.nanquantile(X, self.hi, axis=0); return self
    def transform(self, X): return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def load_cached(csv):
    """load() with a pickle cache next to the CSV (rebuilt if the CSV changes)."""
    import os, pickle
    cache = csv + '.v3cache.pkl'
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(csv):
        with open(cache, 'rb') as fh: return pickle.load(fh)
    out = load(csv)
    with open(cache, 'wb') as fh: pickle.dump(out, fh)
    return out
