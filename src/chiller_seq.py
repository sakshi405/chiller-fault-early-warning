"""Phase 2: sequence windows, RUL labels and LSTM training for the chiller. Everything is causal."""
import copy
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import phase1 as p1
from rul_lstm import DEVICE, LSTMRegressor, set_seed

CAP = 14.0                 # days: "more than 14 days away" is treated as healthy
STEP_ROWS = 24             # one sequence step = 6 hours = 24 readings
SEQ_FEATURES = ["cop_resid_now", "Vibration_mm_s_now", "Supply_Air_Temp_C_now", "delta_T_now", "kw_per_load_now",
                "Indoor_Temp_C_now", "outdoor_temp_now", "load_now"]


def spike_sigma(raw):
    """The training-only noise scale of the Phase 1 spike test (CELL 9), needed to clean new data later."""
    d = raw.drop_duplicates("Timestamp").set_index("Timestamp").sort_index()
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="15min"))
    d = d[d.index <= p1.TRAIN_END]
    out = {}
    for c in p1.SENSORS:
        lo, hi = p1.PHYSICAL_LIMITS[c]
        x = d[c].mask((d[c] < lo) | (d[c] > hi)).diff().dropna()
        out[c] = 1.4826 * float(np.median(np.abs(x - x.median())))
    return out


def rul_labels(clean, y):
    """Days to the next fault onset, capped. NaN where Phase 1 gives no label or the cap cannot be verified."""
    idx = clean.index
    fault = clean["Fault"].fillna(0).astype(int)
    onset = pd.Series(idx.where(fault.diff() == 1), index=idx)
    nxt = onset.shift(-1).bfill()
    days = ((nxt - idx) / pd.Timedelta("1D")).to_numpy(float)
    unseen = np.isnan(days) & np.asarray(idx + pd.Timedelta(days=CAP) <= idx.max())
    rul = np.where(unseen, CAP, np.minimum(days, CAP))
    # is the label fully decided by data up to TRAIN_END?
    decided = (nxt <= p1.TRAIN_END).to_numpy() | np.asarray(idx + pd.Timedelta(days=CAP) <= p1.TRAIN_END)
    return pd.DataFrame({"rul": np.where(y.isna(), np.nan, rul), "train_ok": decided}, index=idx)


def life_floor(clean):
    """First row of the current life (after the last repair). Windows never reach back past it."""
    fault = clean["Fault"].fillna(0).astype(int)
    pos = pd.Series(np.arange(len(clean)), index=clean.index)
    return pos.where(fault.diff() == -1).ffill().fillna(0).astype(int).to_numpy()


class Scaler:
    """Mean / std learned on training rows only."""

    def fit(self, x):
        self.mean_, self.std_ = x.mean(), x.std()
        return self

    def transform(self, x):
        return ((x - self.mean_) / self.std_).clip(-10, 10)


def make_sequences(feats, clean, rows, scaler, steps):
    """[len(rows), steps, features]. Each step is a trailing 6-hour mean; the last step ends one reading before t
    (the Phase 1 '_now' features are already lagged). Steps before the last repair repeat the first valid step."""
    x = feats[SEQ_FEATURES].rolling(STEP_ROWS, min_periods=1).mean().ffill(limit=4 * STEP_ROWS)
    a = scaler.transform(x).fillna(0.0).to_numpy("float32")
    r = clean.index.get_indexer(rows)
    assert (r >= 0).all()
    floor = np.minimum(life_floor(clean)[r] + STEP_ROWS + 1, r)
    back = np.arange(steps - 1, -1, -1) * STEP_ROWS
    return a[np.maximum(r[:, None] - back[None, :], floor[:, None])]


def ensure_data(seed):
    out = p1.DATA / f"seed_{seed}"
    if not (out / "chiller_sensor_data.csv").exists():
        subprocess.run([sys.executable, "src/generate_data.py", "--seed", str(seed), "--out-dir", str(out)], check=True,
                       capture_output=True)
    return out


def prepare(seed):
    """Phase 1 stages 1-3 for one dataset, plus the RUL labels."""
    out = ensure_data(seed)
    raw = pd.read_csv(out / "chiller_sensor_data.csv", parse_dates=["Timestamp"])
    clean = p1.clean_raw(raw)
    lab = p1.make_labels(clean, p1.HORIZON_DAYS, p1.RECOVERY_DAYS)
    split = p1.assign_split(clean.index, p1.HORIZON_DAYS)
    cop_model = p1.fit_cop_model(clean, lab["y"], split)
    feats = p1.build_features(clean, cop_model)
    names = list(feats.columns)
    table = feats.join(lab).assign(split=split).join(rul_labels(clean, lab["y"]))
    table = table[table["y"].notna()]
    fault = clean["Fault"].fillna(0).astype(int)
    truth = pd.read_csv(out / "generator_truth_events.csv", parse_dates=["drift_start", "onset", "end"])
    train = table[table["split"] == "train"]
    return dict(seed=seed, raw=raw, clean=clean, feats=feats, names=names, table=table, train=train,
                train_seq=train[train["train_ok"] & train["rul"].notna()].iloc[::4],       # hourly: neighbours are near copies
                val=p1.period_rows(table, p1.TRAIN_END, p1.VAL_END),
                test=p1.period_rows(table, p1.VAL_END, clean.index.max()),
                onsets=clean.index[fault.diff() == 1], truth=truth[truth["kind"] == "fault"], cop_model=cop_model,
                scaler=Scaler().fit(feats.loc[train.index, SEQ_FEATURES]))


def fit_lstm(Xtr, ytr, Xva, yva, cfg, task, seed):
    """task='rul': Huber loss on RUL / CAP.  task='fault': weighted cross-entropy on the Phase 1 label."""
    set_seed(seed)
    model = LSTMRegressor(Xtr.shape[2], cfg["hidden"], cfg["layers"], cfg["dropout"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scale = CAP if task == "rul" else 1.0
    loss_fn = nn.HuberLoss(delta=0.2) if task == "rul" else nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor((1 - ytr.mean()) / ytr.mean(), dtype=torch.float32, device=DEVICE))
    T = lambda a: torch.as_tensor(np.asarray(a, "float32"), device=DEVICE)
    dl = DataLoader(TensorDataset(T(Xtr), T(ytr / scale)), cfg["batch"], shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    Xv, yv = T(Xva), T(yva / scale)
    best, best_ep, state, hist = np.inf, 0, None, []
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        tot = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xv), yv).item()
        hist.append((ep, tot / len(Xtr), v))
        if v < best - 1e-6:
            best, best_ep, state = v, ep, copy.deepcopy(model.state_dict())
        elif ep - best_ep >= cfg["patience"]:
            break
    model.load_state_dict(state)
    return model.eval(), pd.DataFrame(hist, columns=["epoch", "train_loss", "val_loss"]), best


def predict_seq(model, X, task):
    with torch.no_grad():
        z = torch.cat([model(torch.as_tensor(X[i:i + 4096], device=DEVICE)).cpu() for i in range(0, len(X), 4096)])
    return (torch.sigmoid(z) if task == "fault" else (z * CAP).clamp(0, CAP)).numpy()


def rul_to_score(rul):
    """Risk score for the Phase 1 alarm code: 0 = 14+ days left, 1 = fault now. Threshold 0.5 = '7 days left'."""
    return 1 - np.clip(rul, 0, CAP) / CAP
