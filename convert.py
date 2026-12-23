"""UAV-SEAD conversion v2: PX4 flight logs (.ulg) -> one row per second of flight.

What it does
  * reads both older (e.g. PX4 1.8) and newer PX4 topic names (barometer, external positioning, GPS,
    actuator controls), so the indoor positioning is found in almost every flight
  * adds EKF innovations, CPU load, range-finder min/max, IMU min/max, message counts per topic per second
  * records per flight: PX4 version, airframe (SYS_AUTOSTART), EKF height/aiding settings, data sources used
  * drops the partial second before the first IMU reading
  * every flight is saved as soon as it is converted; rerunning skips finished flights
  * the next logs are downloaded from Hugging Face while the current one is converted

Usage
  python convert.py --test 5        convert 5 varied flights and print a check report (run this first)
  python convert.py                 convert every flight (all normal flights, Uncategorized skipped)
  python convert.py --merge         join the per-flight files into sead_windows_v2.csv.gz
Requires: pip install pyulog huggingface_hub pandas numpy
"""
import argparse, json, os, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

REPO = 'aykutkabaoglu/uav-flight-anomaly-dataset'
WIN_US = 1_000_000
TOPICS = ['sensor_combined', 'vehicle_attitude', 'vehicle_local_position', 'vehicle_local_position_setpoint',
          'actuator_outputs', 'actuator_controls_0', 'vehicle_torque_setpoint', 'vehicle_thrust_setpoint',
          'battery_status', 'vehicle_air_data', 'sensor_baro', 'distance_sensor', 'estimator_status',
          'ekf2_innovations', 'estimator_innovations',
          'vehicle_visual_odometry', 'vehicle_mocap_odometry', 'vehicle_vision_position', 'att_pos_mocap',
          'vehicle_gps_position', 'sensor_gps', 'vehicle_status', 'vehicle_land_detected', 'cpuload']
PARAMS = ['SYS_AUTOSTART', 'EKF2_HGT_MODE', 'EKF2_HGT_REF', 'EKF2_AID_MASK', 'EKF2_EV_CTRL', 'EKF2_GPS_CTRL',
          'EKF2_RNG_CTRL', 'EKF2_BARO_CTRL', 'BAT_CAPACITY']
S4 = ['mean', 'std', 'min', 'max']


# ---------------------------------------------------------------- helpers
def topic(ulog, name, fields, pick=None):
    """One topic as a DataFrame (timestamp + renamed fields). fields = {out: [candidate source names]}.
    Returns None if the topic or all fields are missing. pick(d) can choose among multi-instances."""
    cands = [d for d in ulog.data_list if d.name == name]
    if not cands: return None
    d = pick(cands) if pick else sorted(cands, key=lambda x: x.multi_id)[0]
    cols = {}
    for out, srcs in fields.items():
        for s in ([srcs] if isinstance(srcs, str) else srcs):
            if s in d.data: cols[out] = d.data[s].astype(float); break
    if not cols: return None
    return pd.DataFrame({'timestamp': d.data['timestamp'].astype(np.int64), **cols})


def agg(df, t0, how, count_name=None):
    """Group into 1-s windows; how = {column: [stats]}; optional message count per second."""
    if df is None: return None
    key = ((df['timestamp'] - t0) // WIN_US).rename('win')
    g = df.drop(columns='timestamp').groupby(key)
    parts = []
    for col, stats in how.items():
        if col in df.columns:
            a = g[col].agg(stats); a.columns = [f'{col}_{s}' for s in stats]; parts.append(a)
    if count_name: parts.append(g.size().rename(count_name).to_frame())
    return pd.concat(parts, axis=1) if parts else None


def downward_range(cands):
    """Prefer the downward-facing distance sensor (orientation 25)."""
    for d in cands:
        if 'orientation' in d.data and len(d.data['orientation']) and np.median(d.data['orientation']) == 25: return d
    return sorted(cands, key=lambda x: x.multi_id)[0]


def bitcount(a):
    a = np.nan_to_num(a).astype(np.int64)
    return np.array([bin(int(v)).count('1') for v in a], float)


def sw_version(info):
    v = info.get('ver_sw_release')
    try:
        v = int(v)
        if v > 0: return f'{(v >> 24) & 255}.{(v >> 16) & 255}.{(v >> 8) & 255}'
    except Exception: pass
    return str(info.get('ver_sw', ''))[:12]


# ---------------------------------------------------------------- one flight
def process(path, key, annotations):
    from pyulog import ULog
    ulog = ULog(path, message_name_filter_list=TOPICS, disable_str_exceptions=True)
    meta = {'flight': key, 'hw': str(ulog.msg_info_dict.get('ver_hw', '')),
            'sys_name': str(ulog.msg_info_dict.get('sys_name', '')), 'px4_version': sw_version(ulog.msg_info_dict)}
    for p in PARAMS: meta['param_' + p] = ulog.initial_parameters.get(p, np.nan)
    present = sorted({d.name for d in ulog.data_list}); meta['topics_present'] = ';'.join(present)

    imu = topic(ulog, 'sensor_combined', {**{f'a{a}': f'accelerometer_m_s2[{i}]' for i, a in enumerate('xyz')},
                                          **{f'g{a}': f'gyro_rad[{i}]' for i, a in enumerate('xyz')},
                                          'baro_old': 'baro_alt_meter'})
    if imu is None or 'ax' not in imu: return None, meta, 'no IMU (sensor_combined)'
    t0 = int(imu['timestamp'].iloc[0])
    B = []
    B.append(agg(imu, t0, {c: S4 for c in ['ax', 'ay', 'az', 'gx', 'gy', 'gz']}, 'n_imu'))

    # attitude
    att = topic(ulog, 'vehicle_attitude', {f'q{i}': f'q[{i}]' for i in range(4)})
    if att is not None and len(att.columns) == 5:
        q0, q1, q2, q3 = att.q0, att.q1, att.q2, att.q3
        att['roll'] = np.degrees(np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 ** 2 + q2 ** 2)))
        att['pitch'] = np.degrees(np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1)))
        B.append(agg(att, t0, {'roll': ['mean', 'std'], 'pitch': ['mean', 'std']}, 'n_att'))

    # EKF local position
    lp = topic(ulog, 'vehicle_local_position', {c: c for c in
               ['x', 'y', 'z', 'vx', 'vy', 'vz', 'eph', 'epv', 'dist_bottom', 'xy_valid', 'z_valid',
                'dist_bottom_valid', 'xy_reset_counter', 'z_reset_counter']})
    if lp is not None:
        for c in ['xy_reset_counter', 'z_reset_counter']:          # number of position resets in the second
            if c in lp: lp[c.replace('_counter', 's')] = lp[c].diff().fillna(0).abs().clip(upper=255)
        B.append(agg(lp, t0, {'x': ['mean'], 'y': ['mean'], 'z': ['mean', 'std'], 'vx': ['mean', 'std'],
                              'vy': ['mean', 'std'], 'vz': ['mean', 'std'], 'eph': ['mean', 'max'],
                              'epv': ['mean', 'max'], 'dist_bottom': ['mean'], 'xy_valid': ['min'],
                              'z_valid': ['min'], 'dist_bottom_valid': ['min'], 'xy_resets': ['sum'],
                              'z_resets': ['sum']}, 'n_lpos'))
    B.append(agg(topic(ulog, 'vehicle_local_position_setpoint', {'sp_x': 'x', 'sp_y': 'y', 'sp_z': 'z'}), t0,
                 {'sp_x': ['mean'], 'sp_y': ['mean'], 'sp_z': ['mean']}))

    # motors
    ao = topic(ulog, 'actuator_outputs', {f'm{i}': f'output[{i}]' for i in range(4)})
    if ao is not None and len(ao.columns) == 5:
        m = ao[['m0', 'm1', 'm2', 'm3']]
        ao = ao[['timestamp']].assign(motor_mean=m.mean(axis=1), motor_spread=m.max(axis=1) - m.min(axis=1),
                                      motor_min=m.min(axis=1), motor_max=m.max(axis=1))
        B.append(agg(ao, t0, {'motor_mean': ['mean', 'std'], 'motor_spread': ['mean', 'max'],
                              'motor_min': ['min'], 'motor_max': ['max']}, 'n_motor'))
    # controller demands (roll, pitch, yaw torque and thrust)
    ac = topic(ulog, 'actuator_controls_0', {'ctl_roll': 'control[0]', 'ctl_pitch': 'control[1]',
                                             'ctl_yaw': 'control[2]', 'ctl_thrust': 'control[3]'})
    if ac is None:   # PX4 >= 1.14
        ts = topic(ulog, 'vehicle_torque_setpoint', {'ctl_roll': 'xyz[0]', 'ctl_pitch': 'xyz[1]', 'ctl_yaw': 'xyz[2]'})
        th = topic(ulog, 'vehicle_thrust_setpoint', {'ctl_thrust': 'xyz[2]'})
        for t in (ts, th): B.append(agg(t, t0, {c: ['mean', 'std'] for c in ['ctl_roll', 'ctl_pitch', 'ctl_yaw', 'ctl_thrust']}))
    else:
        B.append(agg(ac, t0, {c: ['mean', 'std'] for c in ['ctl_roll', 'ctl_pitch', 'ctl_yaw', 'ctl_thrust']}))

    # battery
    B.append(agg(topic(ulog, 'battery_status', {'volt': ['voltage_filtered_v', 'voltage_v'], 'curr':
                       ['current_filtered_a', 'current_a'], 'remaining': 'remaining'}), t0,
                 {'volt': ['mean'], 'curr': ['mean', 'std'], 'remaining': ['mean']}))

    # barometer: newest name first, then the older locations
    baro, src = topic(ulog, 'vehicle_air_data', {'baro_alt': 'baro_alt_meter'}), 'vehicle_air_data'
    if baro is None and 'baro_old' in imu and imu['baro_old'].notna().any() and (imu['baro_old'] != 0).any():
        baro, src = imu[['timestamp', 'baro_old']].rename(columns={'baro_old': 'baro_alt'}), 'sensor_combined'
    if baro is None:
        sb = topic(ulog, 'sensor_baro', {'p': 'pressure'})
        if sb is not None:
            p = sb['p'] * (100.0 if sb['p'].median() < 2000 else 1.0)          # mbar -> Pa when needed
            baro, src = sb[['timestamp']].assign(baro_alt=44330.0 * (1 - (p / 101325.0) ** (1 / 5.255))), 'sensor_baro'
    meta['baro_source'] = src if baro is not None else ''
    B.append(agg(baro, t0, {'baro_alt': ['mean', 'std']}, 'n_baro'))

    # range finder (downward)
    B.append(agg(topic(ulog, 'distance_sensor', {'range': 'current_distance', 'range_q': 'signal_quality'},
                       pick=downward_range), t0, {'range': S4, 'range_q': ['min']}, 'n_range'))

    # EKF status
    es = topic(ulog, 'estimator_status', {'pos_tr': 'pos_test_ratio', 'vel_tr': 'vel_test_ratio',
               'hgt_tr': 'hgt_test_ratio', 'mag_tr': 'mag_test_ratio', 'hagl_tr': 'hagl_test_ratio',
               'vibe0': 'vibe[0]', 'vibe1': 'vibe[1]', 'vibe2': 'vibe[2]', 'innov_flags': 'innovation_check_flags',
               'fault_flags': 'filter_fault_flags', 'gps_fail_flags': 'gps_check_fail_flags'})
    if es is not None:
        for c in ['innov_flags', 'fault_flags', 'gps_fail_flags']:
            if c in es: es[c] = bitcount(es[c])                              # number of flags raised
        B.append(agg(es, t0, {c: ['max'] for c in ['pos_tr', 'vel_tr', 'hgt_tr', 'mag_tr', 'hagl_tr', 'vibe0',
                                                    'vibe1', 'vibe2', 'innov_flags', 'fault_flags', 'gps_fail_flags']},
                     'n_est'))

    # EKF innovations (sensor minus EKF prediction)
    inn = topic(ulog, 'ekf2_innovations', {**{f'v{i}': f'vel_pos_innov[{i}]' for i in range(6)},
                                           'hagl': 'hagl_innov', **{f'mg{i}': f'mag_innov[{i}]' for i in range(3)}})
    if inn is not None:
        z = lambda c: inn[c] if c in inn else pd.Series(np.nan, index=inn.index)
        I = inn[['timestamp']].copy()
        I['innov_vel_xy'] = np.hypot(z('v0'), z('v1')); I['innov_vel_z'] = z('v2').abs()
        I['innov_pos_xy'] = np.hypot(z('v3'), z('v4')); I['innov_pos_z'] = z('v5').abs()
        I['innov_hagl'] = z('hagl').abs()
        I['innov_mag'] = np.sqrt(z('mg0') ** 2 + z('mg1') ** 2 + z('mg2') ** 2)
        meta['innov_source'] = 'ekf2_innovations'
        inn = I
    else:
        ni = topic(ulog, 'estimator_innovations', {
            'gh0': 'gps_hpos[0]', 'gh1': 'gps_hpos[1]', 'gv': 'gps_vpos', 'gw0': 'gps_hvel[0]', 'gw1': 'gps_hvel[1]',
            'gwz': 'gps_vvel', 'eh0': 'ev_hpos[0]', 'eh1': 'ev_hpos[1]', 'ev': 'ev_vpos', 'ew0': 'ev_hvel[0]',
            'ew1': 'ev_hvel[1]', 'ewz': 'ev_vvel', 'baro': 'baro_vpos', 'rng': 'rng_vpos', 'hagl': 'hagl',
            'mg0': 'mag_field[0]', 'mg1': 'mag_field[1]', 'mg2': 'mag_field[2]'})
        I = None
        if ni is not None:
            z = lambda c: ni[c] if c in ni else pd.Series(0.0, index=ni.index)
            I = ni[['timestamp']].copy()
            I['innov_pos_xy'] = np.maximum(np.hypot(z('gh0'), z('gh1')), np.hypot(z('eh0'), z('eh1')))
            I['innov_vel_xy'] = np.maximum(np.hypot(z('gw0'), z('gw1')), np.hypot(z('ew0'), z('ew1')))
            I['innov_vel_z'] = np.maximum(z('gwz').abs(), z('ewz').abs())
            I['innov_pos_z'] = np.max(np.vstack([z(c).abs() for c in ['gv', 'ev', 'baro', 'rng']]), 0)
            I['innov_baro'] = z('baro').abs(); I['innov_rng'] = z('rng').abs(); I['innov_hagl'] = z('hagl').abs()
            I['innov_mag'] = np.sqrt(z('mg0') ** 2 + z('mg1') ** 2 + z('mg2') ** 2)
            meta['innov_source'] = 'estimator_innovations'
        inn = I
    if inn is not None:
        B.append(agg(inn, t0, {c: ['mean', 'max'] for c in inn.columns if c != 'timestamp'}))
    else:
        meta['innov_source'] = ''

    # external (indoor) positioning: try every name, keep the first with data
    meta['ev_source'] = ''
    for name in ['vehicle_visual_odometry', 'vehicle_mocap_odometry', 'vehicle_vision_position', 'att_pos_mocap']:
        ev = topic(ulog, name, {'ev_x': ['x', 'position[0]'], 'ev_y': ['y', 'position[1]'], 'ev_z': ['z', 'position[2]']})
        if ev is not None and len(ev) > 0 and ev[['ev_x', 'ev_y']].notna().any().any():
            meta['ev_source'] = name
            B.append(agg(ev, t0, {'ev_x': ['mean'], 'ev_y': ['mean'], 'ev_z': ['mean', 'std']}, 'n_ev'))
            break

    # GPS
    gf = {'sats': 'satellites_used', 'fix': 'fix_type', 'gps_eph': 'eph', 'gps_epv': 'epv', 'gps_noise': 'noise_per_ms',
          'gps_jam': 'jamming_indicator', 'gps_svar': 's_variance_m_s', 'gps_vel': 'vel_m_s'}
    gps = topic(ulog, 'vehicle_gps_position', gf)
    gps = gps if gps is not None else topic(ulog, 'sensor_gps', gf)
    if gps is not None:
        for c in ['gps_eph', 'gps_epv']:                                   # PX4 code for "no valid value"
            if c in gps: gps.loc[gps[c] >= 1e5, c] = np.nan
    B.append(agg(gps, t0, {'sats': ['mean'], 'fix': ['min'], 'gps_eph': ['mean'], 'gps_epv': ['mean'],
                           'gps_noise': ['mean'], 'gps_jam': ['max'], 'gps_svar': ['mean'], 'gps_vel': ['mean']}, 'n_gps'))

    # status, landing, CPU
    B.append(agg(topic(ulog, 'vehicle_status', {'nav_state': 'nav_state', 'arming_state': 'arming_state'}), t0,
                 {'nav_state': ['last'], 'arming_state': ['last']}))
    B.append(agg(topic(ulog, 'vehicle_land_detected', {'landed': 'landed'}), t0, {'landed': ['last']}))
    B.append(agg(topic(ulog, 'cpuload', {'cpu': 'load', 'ram': 'ram_usage'}), t0, {'cpu': ['mean', 'max'], 'ram': ['mean']}))

    df = pd.concat([b for b in B if b is not None], axis=1).sort_index()
    for c in ['nav_state_last', 'arming_state_last', 'landed_last']:   # status is logged only on change
        if c in df: df[c] = df[c].ffill()
    df.index.name = 'win'; df = df.reset_index()
    df = df[df['win'] >= 0].copy()                                    # partial second before the first IMU reading
    for c in [c for c in df.columns if c.startswith('n_')]: df[c] = df[c].fillna(0)
    df['t_start_us'] = t0 + df['win'] * WIN_US
    df['gap_before'] = df['win'].diff().fillna(1) - 1                 # seconds missing before this row

    # labels from the expert time ranges (same logic as v1)
    classes = sorted({a['class'] for a in annotations})
    df['flight_label'] = '|'.join(classes)
    df['label'] = 'Normal' if classes == ['Normal'] else 'Unlabelled'
    df['anom_signals'] = ''; df['labels_all'] = ''
    for a in annotations:
        if a['class'] in ('Normal', 'Uncategorized'): continue
        for sig, rngs in a['ranges']:
            for s, e in rngs:
                hit = (df.t_start_us < e) & (df.t_start_us + WIN_US > s)
                df.loc[hit, 'label'] = a['class']
                df.loc[hit, 'anom_signals'] = (df.loc[hit, 'anom_signals'] + ';' + sig).str.strip(';')
                new = hit & ~df['labels_all'].str.split('|').apply(lambda L: a['class'] in L)
                df.loc[new, 'labels_all'] = (df.loc[new, 'labels_all'] + '|' + a['class']).str.strip('|')
    df['n_labels'] = df['labels_all'].apply(lambda s: len(s.split('|')) if s else 0)
    for k, v in meta.items():
        if k != 'topics_present': df[k] = v
    df.insert(0, 'flight', df.pop('flight'))
    return df, meta, 'ok'


# ---------------------------------------------------------------- driver
def safe(key): return key.replace('/', '__').replace('\\', '__').replace(':', '-')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='sead_raw', help='temporary folder for downloaded logs')
    ap.add_argument('--out', default='converted_v2', help='folder for per-flight files and logs')
    ap.add_argument('--test', type=int, default=0, help='convert only N varied flights and print a report')
    ap.add_argument('--limit_normal', type=int, default=0, help='keep N random normal flights (0 = all)')
    ap.add_argument('--keep_logs', action='store_true', help='do not delete .ulg files after conversion')
    ap.add_argument('--retry_failed', action='store_true')
    ap.add_argument('--merge', action='store_true', help='join the per-flight files into one CSV')
    A = ap.parse_args()
    fdir = os.path.join(A.out, 'flights'); os.makedirs(fdir, exist_ok=True)
    status_path = os.path.join(A.out, 'status.csv'); meta_path = os.path.join(A.out, 'flight_meta.jsonl')

    if A.merge:
        files = sorted(f for f in os.listdir(fdir) if f.endswith('.csv.gz'))
        res = pd.concat((pd.read_csv(os.path.join(fdir, f), low_memory=False) for f in files), ignore_index=True)
        out = os.path.join(A.out, 'sead_windows_v2.csv.gz'); res.to_csv(out, index=False)
        print(f'{len(files)} flights, {len(res)} rows, {res.shape[1]} columns -> {out}')
        print(res['label'].value_counts().to_string()); return

    from huggingface_hub import hf_hub_download
    os.makedirs(A.data, exist_ok=True)
    mapping = json.load(open(hf_hub_download(REPO, 'mapping.json', repo_type='dataset', local_dir=A.data)))
    cls = {k: sorted({x['class'] for x in v['annotations']}) for k, v in mapping.items()}
    keys = [k for k in mapping if cls[k] != ['Uncategorized']]
    if A.limit_normal:
        normal = [k for k in keys if cls[k] == ['Normal']]
        drop = set(np.random.default_rng(42).choice(normal, len(normal) - A.limit_normal, replace=False))
        keys = [k for k in keys if k not in drop]
    if A.test:   # one flight per class, then fill up; spread over the dataset in time
        rng = np.random.default_rng(7); pick = []
        for c in ['Mechanical', 'External Position', 'Global Position', 'Altitude', 'Normal']:
            pool = [k for k in keys if c in cls[k] and k not in pick]
            if pool: pick.append(pool[rng.integers(len(pool))])
        rest = [k for k in keys if k not in pick]
        pick += list(rng.choice(rest, max(0, A.test - len(pick)), replace=False))
        keys = pick[:A.test]

    done = set()
    if os.path.exists(status_path):
        st = pd.read_csv(status_path)
        done = set(st.loc[st.status == 'ok', 'flight']) | (set() if A.retry_failed else set(st.loc[st.status != 'ok', 'flight']))
    todo = [k for k in keys if k not in done and not os.path.exists(os.path.join(fdir, safe(k) + '.csv.gz'))]
    print(f'{len(keys)} flights selected, {len(keys) - len(todo)} already done, {len(todo)} to convert', flush=True)

    def download(k):
        try: return hf_hub_download(REPO, f'ulg_files/{k}.ulg', repo_type='dataset', local_dir=A.data), None
        except Exception as e: return None, 'download error: ' + repr(e)[:200]

    t_start = time.time(); metas = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {k: pool.submit(download, k) for k in todo[:6]}
        for i, k in enumerate(todo):
            if i + 6 < len(todo): futs[todo[i + 6]] = pool.submit(download, todo[i + 6])
            path, err = futs.pop(k).result()
            status, meta = err, {'flight': k}
            if path:
                try:
                    df, meta, status = process(path, k, mapping[k]['annotations'])
                    if df is not None:
                        tmp = os.path.join(fdir, safe(k) + '.tmp.gz'); df.to_csv(tmp, index=False, compression='gzip')
                        os.replace(tmp, os.path.join(fdir, safe(k) + '.csv.gz'))
                        meta['rows'] = len(df)
                except Exception as e:
                    status = 'error: ' + repr(e)[:200]; traceback.print_exc()
                if not A.keep_logs:
                    try: os.remove(path)
                    except OSError: pass
            new = not os.path.exists(status_path)
            pd.DataFrame([{'flight': k, 'status': status, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}]).to_csv(
                status_path, mode='a', header=new, index=False)
            with open(meta_path, 'a') as fh: fh.write(json.dumps(meta, default=str) + '\n')
            metas.append(meta)
            el = time.time() - t_start; eta = el / (i + 1) * (len(todo) - i - 1)
            print(f'{i + 1}/{len(todo)}  {status[:40]:40s}  elapsed {el / 60:.0f} min  '
                  f'finish in ~{eta / 60:.0f} min (about {time.strftime("%H:%M", time.localtime(time.time() + eta))})', flush=True)

    if A.test:
        print('\n================ TEST REPORT ================')
        for m in metas:
            k = m['flight']; p = os.path.join(fdir, safe(k) + '.csv.gz')
            print(f"\n{k}  [{'|'.join(cls[k])}]  PX4 {m.get('px4_version')}  airframe {m.get('param_SYS_AUTOSTART')}  rows {m.get('rows')}")
            print(f"  barometer from: {m.get('baro_source') or 'NOT FOUND'}   external position from: "
                  f"{m.get('ev_source') or 'none'}   innovations from: {m.get('innov_source') or 'NOT FOUND'}")
            print(f"  EKF height mode {m.get('param_EKF2_HGT_MODE')}  aid mask {m.get('param_EKF2_AID_MASK')}")
            if os.path.exists(p):
                d = pd.read_csv(p, low_memory=False)
                chk = ['ax_mean', 'roll_mean', 'eph_mean', 'motor_mean_mean', 'ctl_thrust_mean', 'curr_mean', 'baro_alt_mean',
                       'range_mean', 'pos_tr_max', 'innov_pos_z_mean', 'ev_x_mean', 'sats_mean', 'cpu_mean', 'nav_state_last']
                print('  share of seconds with data: ' + ', '.join(
                    f"{c.rsplit('_', 1)[0]} {d[c].notna().mean():.0%}" if c in d else f"{c.rsplit('_', 1)[0]} -" for c in chk))
                print(f"  IMU readings per second: median {d['n_imu'].median():.0f}, seconds below 150: {(d['n_imu'] < 150).sum()}"
                      f"   gaps: {(d['gap_before'] > 0).sum()}   anomaly seconds: {(~d['label'].isin(['Normal', 'Unlabelled'])).sum()}")
            print(f"  topics found: {m.get('topics_present', '')}")
        print('\nCheck this report before the full run.')


if __name__ == '__main__':
    main()
