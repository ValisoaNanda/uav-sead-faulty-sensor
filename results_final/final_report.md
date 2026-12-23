# Final evaluation: repeated 5-fold CV over all flights (fresh splits)

Repetitions completed: [0, 1]

## Events detected at a fixed false-alarm rate (mean over repetitions; each repetition in brackets)

| detector | 1 per hour | 2 per hour | 5 per hour |
|---|---|---|---|
| RF | 0.20 [0.20, 0.20] | 0.28 [0.31, 0.25] | 0.42 [0.38, 0.46] |
| SGN | 0.23 [0.18, 0.29] | 0.37 [0.36, 0.38] | 0.48 [0.49, 0.47] |
| consistency detector alone | 0.11 [0.12, 0.10] | 0.29 [0.29, 0.29] | 0.42 [0.39, 0.44] |
| RF + SGN (average) | 0.25 [0.28, 0.22] | 0.31 [0.33, 0.29] | 0.51 [0.46, 0.56] |
| RF + SGN + consistency (combination) | 0.18 [0.15, 0.21] | 0.35 [0.30, 0.40] | 0.57 [0.54, 0.59] |

## Detection per class at 2 false alarms per hour

| detector | Mechanical | External Position | Global Position | Altitude |
|---|---|---|---|---|
| RF + SGN (average) | 0.46 | 0.46 | 0.27 | 0.01 |
| RF + SGN + consistency (combination) | 0.30 | 0.42 | 0.66 | 0.07 |

## Type correct for detected events (alarm threshold at 2 false alarms per hour)

- RF + SGN (average): 0.99 (events per repetition: 170, 147)
- RF + SGN + consistency (combination): 0.95 (events per repetition: 154, 204)

## Attribution: most unusual sensor group vs the expert evidence (anomaly seconds)

Overall agreement 0.41 (chance 0.14)

| class | agreement | chance | most frequent top groups |
|---|---|---|---|
| Altitude | 0.65 | 0.28 | range 38%, innov 23%, ekf 9% |
| External Position | 0.06 | 0.11 | gps 36%, motion 18%, ekf 16% |
| Global Position | 1.00 | 0.11 | gps 100%, tracking 0% |
| Mechanical | 0.37 | 0.11 | power 37%, tracking 28%, gps 10% |