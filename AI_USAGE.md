# AI usage note

## Tools used

| Tool | Used for |
|---|---|
| Claude (Anthropic) | Writing the data generator, drafting notebook code and README |


## What AI was used for

- **Data generation:** drafting `src/generate_data.py` from the 8 sample rows: environment, fault
  types, gradual degradation, benign drifts and injected data-quality problems.
- **Code:** drafting the notebook's cleaning, labelling, feature, modelling and evaluation code.
- **Writing:** drafting  README

## What I changed or corrected myself

Problems found while reviewing the AI-assisted work and the numbers in my draft:

- **Outlier cleaning claim:** my draft said the 159 flagged values were exactly the injected outliers.
  Checking against the answer key showed 154 correct and 5 false flags (all genuine readings during
  faults); precision 97%, recall 99%.
- **COP model rounding:** the printout shows the load² coefficient as −0.0003, which puts peak
  efficiency at 74% load. The true value, −0.00032, gives about 70%, matching the generator.
- **Label numbers:** corrected positive rates for other horizons and the count of 960 rows per fault.
- **Post-repair exclusion:** corrected the reason. Readings recover at once; the 7-day features
  still contain damaged days.
- **Smoothing window:** changed from "last 16 rows" to "previous 4 hours of clock time"; the row-based
  window caused false alarms right after repairs (CELL 36b).
- **Robustness claims:** corrected that H = 14 is not better (3 false alarms) and that seed 123
  chose Random Forest.




							