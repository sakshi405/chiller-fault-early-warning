# Chiller fault early warning

Predicts whether an HVAC chiller fault will start within the next 10 days, from 15-minute sensor data.
A bonus part estimates how many days are left. Everything runs end to end in one notebook: data
generation, cleaning, labels, features, models, alarms, final test and robustness experiments.

**Final test (September–December, threshold and model fixed beforehand):** LightGBM at threshold 0.5
detected all 3 faults 8.1, 8.1 and 7.6 days ahead, with no false alarms (PR-AUC 0.951).

**Full process on three generated datasets:** 10 of 10 faults detected, 7.4 days ahead on average
(4.0 to 12.4), with 2 false alarms.

## Files

```
.
├── Chiller_Fault_Prediction.ipynb   # the whole project, Stages 0–6, with saved outputs
├── report.pdf                       # 2-page report
├── chiller_sensor_data.csv          # generated dataset (seed 42)
├── test_predictions_final.csv       # predictions for every test timestamp
├── DATA_GENERATION_PROMPT.md        # how the dataset was generated
├── AI_USAGE.md                      # AI usage note
├── requirements.txt                 # exact library versions
└── README.md
```

The notebook creates these folders when it runs:

```
src/                                 # helper files written by the notebook
├── generate_data.py                 # synthetic data generator (seeded)
├── phase1.py                        # Phase 1 functions, copied from the notebook
├── rul_lstm.py, rul_tft.py          # LSTM and TFT models
├── chiller_seq.py                   # sequences and days-left label
└── predict_chiller.py               # scores a new sensor log with the saved models
data/
├── chiller_sensor_data.csv          # raw generated data (the modelling input)
├── generator_truth_events.csv       # generator answer key: checks only, never a model input
├── chiller_clean.parquet            # cleaned 15-minute grid (Stage 1)
├── fault_events_from_data.csv       # fault starts and ends found in the data
├── model_table.parquet              # 55 features + label + split (Stage 2)
├── test_predictions.csv             # Phase 1 predictions
├── test_predictions_final.csv       # deliverable: Phase 1 + Phase 2 predictions
└── seed_42/, seed_7/, seed_123/     # datasets for the robustness experiments
artifacts/chiller/                   # saved models, settings, metrics and charts
```

## How to run

### Google Colab (used for the submitted results)

1. Open [colab.research.google.com](https://colab.research.google.com) and upload `Chiller_Fault_Prediction.ipynb`.
2. Choose *Runtime → Run all*. Nothing else has to be uploaded, and the notebook installs what is missing.
3. Wait about 30 minutes on the standard CPU runtime. A GPU is not used.
4. Download the files you need from `data/`. Colab deletes them when the session ends.

### On your own computer

Tested with **Python 3.13**. Run these commands in the project folder:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Chiller_Fault_Prediction.ipynb
```

Then choose *Run All*. For a quick check of the code only, set the environment variable `RUL_FAST=1`
before starting Jupyter. The Phase 2 scores are then not meaningful.

### Separate scripts (after the notebook has run once)

```bash
# generate a dataset
python src/generate_data.py --seed 42 --out-dir data/new                    # same data as submitted
python src/generate_data.py --seed 42 --n-faults 12 --out-dir data/new      # other number of faults

# score a sensor log with the saved models, without training
python src/predict_chiller.py --input artifacts/chiller/example_log.csv --output predictions.csv
```

## Key settings

"CELL" is the heading inside the notebook. `In [ ]` is the run number.

| Setting | Heading | Run number | Value |
|---|---|---|---|
| Split dates `TRAIN_END`, `VAL_END` | CELL 4 | `In [6]` | 30 June, 31 August |
| Spike threshold `K_SPIKE` | CELL 10 | `In [12]` | 7 |
| Forward-fill limit | CELL 11 | `In [13]` | 4 readings (1 hour) |
| Prediction horizon `HORIZON_DAYS` | CELL 21 | `In [24]` | 10 days |
| Recovery exclusion `RECOVERY_DAYS` | CELL 21 | `In [24]` | 2 days |
| Alarm smoothing / merge / credit window | CELL 34 | `In [37]` | 4 hours / 1 day / 21 days |
| Model seed `SEED` | CELL 30 | `In [33]` | 42 |
| Days-left cap `CAP` (Phase 2) | Section 6.1 | `In [53]` | 14 days |

**To try another setting,** add a cell after CELL 40 (`In [44]`). It leaves the main results untouched:

```python
print(summary(run_pipeline(42, horizon_days=7, models=["lgbm"])))
```

Stage 6 checks that its settings equal those of Phase 1. If you edit a setting in the table above
directly, also change it in the first code cell of Section 6.1 (`In [50]`), or that cell stops with an error.

The notebook generates data only when the CSV is missing. After changing the generator, delete the
`data/` folder and run everything again.

## Output: `test_predictions_final.csv`

One row per 15-minute timestamp from 1 September to 31 December (11,712 rows).

| Column | Meaning |
|---|---|
| `Timestamp` | Time of the prediction |
| `failure_probability_pct` | LightGBM risk score in %. Not meaningful during a fault or the 2 days after a repair |
| `smoothed_probability_pct` | Average score over the previous 4 hours. It drives the alarm. Blank when not monitored |
| `alarm` | 1 = alarm on (smoothed score at least 50%). Blank when not monitored |
| `rul_days_lstm` | Days until the next fault, LSTM estimate (0 to 14) |
| `rul_days_tft` | Days until the next fault, TFT estimate (0 to 14) |
| `rul_days_tft_p10`, `rul_days_tft_p90` | Lower and upper end of the TFT 10–90% range |
| `label_fault_within_10d` | True label: 1 if a fault starts within 10 days. Blank for excluded rows |
| `true_rul_days_capped` | True days until the next fault, capped at 14. Blank for excluded rows |
| `Fault` | Original fault column |

Scores are **risk scores, not calibrated probabilities**, because the models use balanced class weights.
The first monitored test row is 2 September 04:45, two days after the end of the August fault.

## Library versions

These versions produced the submitted results on Google Colab. They are pinned in `requirements.txt`.

| Library | Version |
|---|---|
| Python | 3.13.18 |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| matplotlib | 3.10.0 |
| statsmodels | 0.15.0 |
| scikit-learn | 1.6.1 |
| lightgbm | 4.6.0 |
| pyarrow | 23.0.1 |
| joblib | 1.6.0 |
| torch | 2.14.1 (CPU) |
| lightning | 2.6.6 |
| pytorch-forecasting | 1.8.0 |

Other versions can change results slightly. The TFT values also differ a little between machines.

## Notes

- **No data leakage:** features use readings up to t − 1 only. The split is chronological with 10-day
  purges. Learned settings (spike scale, COP model) come from training data only. Tested in CELL 27,
  CELL 40b and Sections 6.5 and 6.7.
- **Synthetic data:** results show that the method recovers the simulated wear. Real chillers would
  probably give lower scores. See the report for the limits.
- **Answer key:** `generator_truth_events.csv` is used only to check the data and to interpret results.
