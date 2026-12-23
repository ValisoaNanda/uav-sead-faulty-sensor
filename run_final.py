"""Final evaluation: 2 repetitions x 5 folds, fresh random splits over all flights.
For each fold: Random Forest, SGN network, consistency detector. Resumable.
   python run_final.py --csv path/to/sead_windows_v2.csv.gz
"""
import argparse, os, subprocess, sys, time
ap = argparse.ArgumentParser(); ap.add_argument('--csv', default='sead_windows_v2.csv.gz')
ap.add_argument('--reps', default='0,1'); A = ap.parse_args()
PLAN = [(r, k, m) for r in map(int, A.reps.split(',')) for k in range(5) for m in ['rf', 'full', 'scd']]
for i, (r, k, m) in enumerate(PLAN, 1):
    base = os.path.join('results_final', f'rep{r}', m); os.makedirs(base, exist_ok=True)
    if os.path.exists(os.path.join(base, f'fold_{k}.npz')):
        print(f'[{i}/{len(PLAN)}] rep {r} fold {k} {m}: already done'); continue
    print(f'[{i}/{len(PLAN)}] rep {r} fold {k} {m}: started {time.strftime("%H:%M")}', flush=True)
    cmd = ([sys.executable, 'sc_detect.py', str(k), '25', '--rep', str(r), '--csv', A.csv] if m == 'scd' else
           [sys.executable, 'sgn.py', '--config', m, '--fold', str(k), '--rep', str(r), '--csv', A.csv])
    with open(os.path.join(base, f'fold_{k}.log'), 'w') as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f'      {"finished" if rc == 0 else "FAILED, see " + os.path.join(base, f"fold_{k}.log")} {time.strftime("%H:%M")}', flush=True)
subprocess.run([sys.executable, 'final_report.py', '--csv', A.csv])
