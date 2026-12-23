"""Phase 1 functions and settings, written by the notebook from its own cells."""
import subprocess
import sys
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

DATA = Path("data")
STEP = pd.Timedelta("15min")
STEPS_PER_DAY = 96
SENSORS = list(["Outdoor_Temp_C", "Indoor_Temp_C", "Humidity_%", "Chiller_Load_%", "Supply_Air_Temp_C",
                "Return_Air_Temp_C", "Power_kW", "COP", "Vibration_mm_s"])
TRAIN_END = pd.Timestamp("2026-06-30 23:45")
VAL_END = pd.Timestamp("2026-08-31 23:45")
PHYSICAL_LIMITS = {                       # (min, max) a working sensor can plausibly report
    "Outdoor_Temp_C":    (-10, 55),
    "Indoor_Temp_C":     (10, 40),
    "Humidity_%":        (0, 100),
    "Chiller_Load_%":    (0, 100),
    "Supply_Air_Temp_C": (5, 30),
    "Return_Air_Temp_C": (10, 40),
    "Power_kW":          (1, 1200),       # 0 kW while the chiller is loaded = meter glitch
    "COP":               (1, 9),
    "Vibration_mm_s":    (0, 20),
}
K_SPIKE = 7
HORIZON_DAYS = 10      # warn if a fault starts within the next 10 days
RECOVERY_DAYS = 2      # days after a repair that are excluded (chiller just serviced)
ROLL_SIGNALS = ["COP", "cop_resid", "Vibration_mm_s", "Supply_Air_Temp_C",
                "delta_T", "kw_per_load", "Indoor_Temp_C"]
D1, D7 = STEPS_PER_DAY, 7 * STEPS_PER_DAY
MODEL_NAMES = ["rule", "rf", "lgbm"]
RULE_FEATURE = "cop_resid_mean_1d"
SEED = 42
SMOOTH = "4h"
MERGE_GAP = pd.Timedelta(days=1)
ATTRIB = pd.Timedelta(days=21)
THRESHOLDS = np.round(np.arange(0.20, 0.901, 0.05), 2)


def split_of(ts):
    """Which period a timestamp belongs to: train / val / test."""
    return np.where(ts <= TRAIN_END, "train", np.where(ts <= VAL_END, "val", "test"))


def spike_flags(s: pd.Series, sigma: float, k: float) -> pd.Series:
    """Flag x_t when it jumps > k*sigma away from x_{t-1} AND jumps back at x_{t+1},
    while the two neighbours agree with each other.
    A real level change (08:00 occupancy, a repair) jumps once and stays -> not flagged.
    Needs ONE future reading -> in deployment this cleaning runs with a 15-minute delay.
    """
    d1 = s - s.shift(1)                       # jump into x_t
    d2 = s.shift(-1) - s                      # jump out of x_t
    neighbours_gap = (s.shift(-1) - s.shift(1)).abs()
    return ((d1.abs() > k * sigma) & (d2.abs() > k * sigma)
            & (np.sign(d1) != np.sign(d2)) & (neighbours_gap < d1.abs() / 2))


def make_labels(data: pd.DataFrame, horizon_days: int, recovery_days: int) -> pd.DataFrame:
    idx = data.index
    fault = data["Fault"].fillna(0).astype(int)

    # 1. Fault onsets = first row of each fault (0 -> 1)
    onset_flag = fault.diff() == 1

    # 2. For every row: when is the NEXT onset strictly after t?
    onset_times = pd.Series(idx.where(onset_flag), index=idx)    # timestamp at onsets, NaT elsewhere
    next_onset = onset_times.shift(-1).bfill()                  # first onset at t+1 or later
    time_to_onset = next_onset - idx                            # NaT if no later fault exists

    # 3. Label: 1 if that onset is within H days, else 0
    y = (time_to_onset <= pd.Timedelta(days=horizon_days)).astype(float)

    # 4. Rows that must NOT get a label (set to NaN):
    end_flag = fault.diff() == -1                               # first healthy row after a fault
    last_repair = pd.Series(idx.where(end_flag), index=idx).ffill()
    in_recovery = (idx - last_repair) < pd.Timedelta(days=recovery_days)

    no_future_fault = next_onset.isna()
    censored = no_future_fault & (idx + pd.Timedelta(days=horizon_days) > idx.max())

    y[(fault == 1) | in_recovery | data["is_gap"] | censored] = np.nan

    return pd.DataFrame({"y": y, "time_to_onset_h": time_to_onset / pd.Timedelta("1h")})


def assign_split(index: pd.DatetimeIndex, horizon_days: int) -> pd.Series:
    h = pd.Timedelta(days=horizon_days)
    split = pd.Series(split_of(index), index=index)
    # A row's label looks H days ahead; near a boundary it would peek into the next period
    purge = (((index > TRAIN_END - h) & (index <= TRAIN_END)) |
             ((index > VAL_END - h) & (index <= VAL_END)))
    split[purge] = "purged"
    # Warm-up: the first 7 days have incomplete 7-day rolling windows
    split[index < index.min() + pd.Timedelta("7D")] = "warmup"
    return split


def build_features(data: pd.DataFrame, cop_model: LinearRegression) -> pd.DataFrame:
    # Readings up to t-1 only: the spike test needed x_t to clean x_{t-1}, so x_{t-1} is final at t
    s = data[SENSORS].shift(1)

    base = pd.DataFrame(index=data.index)
    # --- physics features
    base["delta_T"] = s["Return_Air_Temp_C"] - s["Supply_Air_Temp_C"]
    base["kw_per_load"] = s["Power_kW"] / s["Chiller_Load_%"].where(s["Chiller_Load_%"] >= 5)   # no division by ~0 load
    X = pd.DataFrame({"t_out": s["Outdoor_Temp_C"], "load": s["Chiller_Load_%"],
                      "load_sq": s["Chiller_Load_%"] ** 2})
    expected = pd.Series(np.nan, index=data.index)
    ok = X.notna().all(axis=1)
    expected[ok] = cop_model.predict(X[ok])
    base["cop_resid"] = s["COP"] - expected            # < 0 : less efficient than it should be
    for c in ["COP", "Vibration_mm_s", "Supply_Air_Temp_C", "Indoor_Temp_C"]:
        base[c] = s[c]

    feats = {}
    # --- latest values (lag 1 step)
    for c in ROLL_SIGNALS:
        feats[f"{c}_now"] = base[c]
    # --- rolling statistics, drift, rate of change, daily lag
    for c in ROLL_SIGNALS:
        x = base[c]
        m1 = x.rolling(D1, min_periods=D1 // 2).mean()
        m7 = x.rolling(D7, min_periods=D7 // 2).mean()
        feats[f"{c}_mean_1d"] = m1
        feats[f"{c}_mean_7d"] = m7
        feats[f"{c}_drift_1d_vs_7d"] = m1 - m7            # recent level vs recent normal
        feats[f"{c}_std_1d"] = x.rolling(D1, min_periods=D1 // 2).std()
        feats[f"{c}_chg_3d"] = m1 - m1.shift(3 * D1)      # how much the daily mean moved in 3 days
        feats[f"{c}_lag_1d"] = x.shift(D1)                # same time yesterday
    # --- operating context
    feats["outdoor_temp_now"] = s["Outdoor_Temp_C"]
    feats["humidity_now"] = s["Humidity_%"]
    feats["load_now"] = s["Chiller_Load_%"]
    # --- calendar
    feats["hour"] = data.index.hour
    feats["day_of_week"] = data.index.day_of_week
    feats["is_occupied"] = (((data.index.day_of_week < 5) & (data.index.hour >= 8) & (data.index.hour < 20))
                            .astype(int))
    return pd.DataFrame(feats, index=data.index)


def fit_models(train_df: pd.DataFrame, feat_cols: list, names=MODEL_NAMES) -> dict:
    """Fit on TRAINING rows only. Returns {name: function(X) -> risk score in [0, 1]}."""
    scorers = {}
    if "rule" in names:
        # One-feature baseline: lower COP residual = higher risk, scaled with TRAINING min/max
        lo, hi = train_df[RULE_FEATURE].min(), train_df[RULE_FEATURE].max()
        scorers["rule"] = lambda X, lo=lo, hi=hi: ((hi - X[RULE_FEATURE]) / (hi - lo)).clip(0, 1).fillna(0).to_numpy()
    if "rf" in names:
        # Bagging: 300 independent deep-ish trees, averaged
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=50, class_weight="balanced",
                                    n_jobs=-1, random_state=SEED).fit(train_df[feat_cols], train_df["y"])
        scorers["rf"] = lambda X, m=rf: m.predict_proba(X[feat_cols])[:, 1]
        scorers["rf"].model = rf
    if "lgbm" in names:
        # Boosting: 400 small trees, each correcting the previous ones
        lg = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                class_weight="balanced", random_state=SEED, verbose=-1
                                ).fit(train_df[feat_cols], train_df["y"])
        scorers["lgbm"] = lambda X, m=lg: m.predict_proba(X[feat_cols])[:, 1]
        scorers["lgbm"].model = lg
    return scorers


def period_rows(mt: pd.DataFrame, start, end) -> pd.DataFrame:
    return mt[(mt.index > start) & (mt.index <= end)]


def alarm_episodes(alarm: pd.Series) -> list:
    eps = []
    for t in alarm.index[alarm.to_numpy()]:
        if eps and t - eps[-1][1] < MERGE_GAP:
            eps[-1][1] = t
        else:
            eps.append([t, t])
    return eps


def event_metrics(index: pd.DatetimeIndex, alarm: pd.Series, onsets: pd.DatetimeIndex) -> dict:
    period_onsets = [o for o in onsets if index.min() < o <= index.max() + pd.Timedelta(days=2)]
    leads = {o: np.nan for o in period_onsets}
    n_false = 0
    for start, _ in alarm_episodes(alarm):
        later = onsets[onsets > start]
        if len(later) and later[0] - start <= ATTRIB:
            if later[0] in leads and np.isnan(leads[later[0]]):
                leads[later[0]] = (later[0] - start) / pd.Timedelta("1D")
        else:
            n_false += 1
    # healthy time: monitored rows whose next onset is more than 21 days away
    nxt = pd.Series(onsets, index=onsets).reindex(index.union(onsets)).bfill().reindex(index)
    healthy_days = ((nxt - index) > ATTRIB).sum() + nxt.isna().sum()
    healthy_days /= STEPS_PER_DAY
    lead_vals = np.array(list(leads.values()))
    return {"detected": int(np.sum(~np.isnan(lead_vals))), "n_faults": len(leads),
            "leads": leads, "mean_lead": np.nanmean(lead_vals) if np.any(~np.isnan(lead_vals)) else np.nan,
            "false_alarms": n_false, "fa_per_30d": n_false / healthy_days * 30 if healthy_days else np.nan}


def evaluate(rows: pd.DataFrame, raw_prob, thr: float, split_name: str, onsets, smooth_window=None) -> dict:
    """Alarms on all monitored rows of the period; row metrics on rows of `split_name` only."""
    prob = pd.Series(raw_prob, index=rows.index)
    win = SMOOTH if smooth_window is None else smooth_window
    smooth = prob.rolling(win).mean() if isinstance(win, str) else prob.rolling(win, min_periods=1).mean()
    alarm = smooth >= thr
    m = (rows["split"] == split_name).to_numpy()
    y = rows["y"].to_numpy()[m]
    out = {"threshold": thr,
           "PR-AUC": average_precision_score(y, smooth[m]), "ROC-AUC": roc_auc_score(y, smooth[m]),
           "precision": precision_score(y, alarm[m], zero_division=0), "recall": recall_score(y, alarm[m]),
           "F1": f1_score(y, alarm[m])}
    out.update(event_metrics(rows.index, alarm, onsets))
    out["smooth"], out["alarm"] = smooth, alarm
    return out


def sweep(rows, raw_prob, split_name, onsets, thresholds=THRESHOLDS) -> pd.DataFrame:
    res = [evaluate(rows, raw_prob, t, split_name, onsets) for t in thresholds]
    keep = ["threshold", "F1", "detected", "n_faults", "mean_lead", "false_alarms", "fa_per_30d"]
    return pd.DataFrame([{k: r[k] for k in keep} | {"leads": list(r["leads"].values())} for r in res])


def pick_threshold(sw: pd.DataFrame) -> pd.Series:
    """Rule 1: best F1 among thresholds that detect every validation fault."""
    ok = sw[sw["detected"] == sw["detected"].max()]
    return ok.loc[ok["F1"].idxmax()]


def clean_raw(raw: pd.DataFrame, sigma: dict = None) -> pd.DataFrame:
    """CELLS 5-11: de-duplicate, regular grid, domain limits, spike test, causal forward-fill.
    sigma: the spike-test scale per sensor; learned on training rows if not given."""
    df_ = raw.drop_duplicates(subset="Timestamp", keep="first").set_index("Timestamp").sort_index()
    observed = df_.index
    df_ = df_.reindex(pd.date_range(df_.index.min(), df_.index.max(), freq="15min", name="Timestamp"))
    df_["is_gap"] = ~df_.index.isin(observed)
    domain = pd.DataFrame({c: (df_[c] < lo) | (df_[c] > hi) for c, (lo, hi) in PHYSICAL_LIMITS.items()})
    out = df_.copy()
    out[SENSORS] = out[SENSORS].mask(domain)
    if sigma is None:
        is_tr = out.index <= TRAIN_END
        sigma = {}
        for c in SENSORS:
            d = out.loc[is_tr, c].diff().dropna()
            sigma[c] = 1.4826 * np.median(np.abs(d - d.median()))
    spikes = pd.DataFrame({c: spike_flags(out[c], sigma[c], K_SPIKE) for c in SENSORS})
    out[SENSORS] = out[SENSORS].mask(spikes)
    out[SENSORS] = out[SENSORS].ffill(limit=4)
    return out


def fit_cop_model(cl: pd.DataFrame, y: pd.Series, sp: pd.Series) -> LinearRegression:
    """CELL 25: normal-behaviour COP model on healthy TRAINING rows."""
    X = pd.DataFrame({"t_out": cl["Outdoor_Temp_C"], "load": cl["Chiller_Load_%"],
                      "load_sq": cl["Chiller_Load_%"] ** 2})
    rows_ = (sp == "train") & (y == 0) & X.notna().all(axis=1) & cl["COP"].notna()
    return LinearRegression().fit(X[rows_], cl.loc[rows_, "COP"])


def run_pipeline(seed: int = 42, horizon_days: int = HORIZON_DAYS, drop_features=(),
                 models=MODEL_NAMES, fixed_model=None) -> dict:
    out_dir = DATA / f"seed_{seed}"
    csv = out_dir / "chiller_sensor_data.csv"
    if not csv.exists():
        subprocess.run([sys.executable, "src/generate_data.py", "--seed", str(seed), "--out-dir", str(out_dir)],
                       check=True, capture_output=True)
    cl = clean_raw(pd.read_csv(csv, parse_dates=["Timestamp"]))
    lab = make_labels(cl, horizon_days, RECOVERY_DAYS)
    sp = assign_split(cl.index, horizon_days)
    feats = build_features(cl, fit_cop_model(cl, lab["y"], sp)).drop(columns=list(drop_features))
    mt = feats.join(lab).assign(split=sp)
    mt = mt[mt["y"].notna()]
    feat_cols = list(feats.columns)
    sc = fit_models(mt[mt["split"] == "train"], feat_cols, models)
    f_ = cl["Fault"].fillna(0).astype(int)
    ons = cl.index[f_.diff() == 1]
    vp, tp = period_rows(mt, TRAIN_END, VAL_END), period_rows(mt, VAL_END, cl.index.max())
    picks = {n: pick_threshold(sweep(vp, s(vp), "val", ons)) for n, s in sc.items()}
    sel = pd.DataFrame(picks).T.astype({"detected": float, "fa_per_30d": float, "mean_lead": float})
    best = fixed_model or sel.sort_values(["detected", "fa_per_30d", "mean_lead"],
                                          ascending=[False, True, False]).index[0]
    thr = float(picks[best]["threshold"])
    val_eval = evaluate(vp, sc[best](vp), thr, "val", ons)
    test_eval = evaluate(tp, sc[best](tp), thr, "test", ons)
    return {"clean": cl, "model_table": mt, "features": feat_cols, "selection": sel, "model": best,
            "threshold": thr, "val": val_eval, "test": test_eval,
            "val_pos_rate": mt.loc[mt["split"] == "val", "y"].mean()}


def summary(r: dict) -> dict:
    t = r["test"]
    return {"model": r["model"], "threshold": r["threshold"], "test PR-AUC": round(t["PR-AUC"], 3),
            "detected": f"{t['detected']}/{t['n_faults']}",
            "lead times (days)": ", ".join(f"{v:.1f}" for v in t["leads"].values() if not np.isnan(v)),
            "mean lead": round(float(t["mean_lead"]), 1), "false alarms": t["false_alarms"]}
