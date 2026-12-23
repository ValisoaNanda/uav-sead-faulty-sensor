# Finding the Faulty Sensor: Anomaly Detection and Attribution for UAV State Estimation

Code for the paper *Finding the Faulty Sensor: Anomaly Detection and Attribution for UAV State Estimation*
(Valisoa Andriafalimanana, 2026). Preprint: https://doi.org/10.5281/zenodo.25556421

The code converts the real PX4 flight logs of the public UAV-SEAD dataset into one-second records,
trains a sensor-group network (SGN), a Random Forest and a self-supervised consistency detector,
and evaluates them on whole anomaly events at fixed false-alarm rates on unseen flights.

## Data

UAV-SEAD (Kabaoglu & Sariel, 2026) is available on Hugging Face under the CC BY 4.0 licence:
`aykutkabaoglu/uav-flight-anomaly-dataset`. The conversion script downloads it automatically;
no data is stored in this repository.

## Installation

    pip install -r requirements.txt

Developed with Python 3.14. A GPU is not required: the full evaluation was run on a laptop CPU.

## Reproducing the results

**1. Convert the flight logs** (several hours; can be stopped and restarted, finished flights are skipped)

    python convert.py --test 5     # optional: convert 5 varied flights and print a check report
    python convert.py              # convert every flight into converted_v2/flights/
    python convert.py --merge      # join them into converted_v2/sead_windows_v2.csv.gz

Failed flights can be retried with `python convert.py --retry_failed`.

**2. Run the final evaluation** (about 5-6 hours on a laptop CPU; resumable)

    python run_final.py --csv converted_v2/sead_windows_v2.csv.gz

This runs 2 repetitions x 5 folds by flight. For each fold it trains the Random Forest, the SGN and the
consistency detector, then writes `results_final/final_report.md`.

The report from the paper's run is included in `results_final/final_report.md`.

## Files

| File | Role | Paper section |
|---|---|---|
| `convert.py` | PX4 logs (.ulg) to one row per second, reading old and new PX4 topic names, with EKF innovations | Data conversion |
| `sead_data.py` | Cleaning, features, excluded setup variables, flight-level split | Data, data audit |
| `sgn.py` | Sensor-group network (SGN) and Random Forest for one fold | Models |
| `sc_detect.py` | Consistency detector trained only on normal flights; suspected sensor group | Models, attribution |
| `events.py` | Event-level metrics at fixed false alarms per hour | Evaluation |
| `run_final.py` | Runs every fold, then the report | Evaluation |
| `final_report.py` | Builds `results_final/final_report.md` | Results |
| `development/` | Scripts and numbers from the development folds that fixed the design before the final run | Method choices |

All design choices (splits, metrics, combination) were fixed on the development folds before the final run.

## Citation

If you use this code, please cite the paper:

    Andriafalimanana, V. (2026). Finding the Faulty Sensor: Anomaly Detection and Attribution for
    UAV State Estimation. Preprint. Zenodo. https://doi.org/10.5281/zenodo.25556421

## Licence

Code: MIT (see `LICENSE`). UAV-SEAD data: CC BY 4.0, by its authors.
