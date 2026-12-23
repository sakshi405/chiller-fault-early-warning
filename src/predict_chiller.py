"""Score a raw chiller log with the saved Phase 1 and Phase 2 models. Works in a fresh session, no training.

    python src/predict_chiller.py --input new_log.csv --output predictions.csv

Input: the same columns as chiller_sensor_data.csv, ideally 8+ days of history. `Fault` marks past faults
(so windows do not reach back past the last repair); if the column is missing, it is taken as 0.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import phase1 as p1
from chiller_seq import CAP, SEQ_FEATURES, make_sequences, predict_seq
from rul_lstm import DEVICE, LSTMRegressor
from rul_tft import load_tft, predict_tft, tft_dataset


class ChillerPredictor:
    def __init__(self, folder="artifacts/chiller"):
        d = Path(folder)
        self.cfg = json.loads((d / "config.json").read_text())
        self.fit = joblib.load(d / "phase1.joblib")          # only load files you trust
        c, n = self.cfg["lstm"], len(SEQ_FEATURES)
        self.lstm = []
        for s in self.cfg["lstm_seeds"]:
            m = LSTMRegressor(n, c["hidden"], c["layers"], c["dropout"])
            m.load_state_dict(torch.load(d / f"lstm_rul_{s}.pth", weights_only=True))
            self.lstm.append(m.to(DEVICE).eval())
        self.tft = [load_tft(d / f"tft_rul_{s}.pth")[0] for s in self.cfg["tft_seeds"]]

    def predict(self, raw, last_only=False):
        raw = raw.copy()
        raw["Timestamp"] = pd.to_datetime(raw["Timestamp"])
        missing = [c for c in p1.SENSORS if c not in raw]
        if missing:
            raise ValueError(f"input is missing columns: {missing}")
        if "Fault" not in raw:
            raw["Fault"] = 0
        clean = p1.clean_raw(raw, sigma=self.fit["sigma"])
        feats = p1.build_features(clean, self.fit["cop_model"])
        prob = pd.Series(self._probability(feats), index=clean.index)
        # no alarms during a fault, in the 2 days after a repair, or while the logger is offline (as in Phase 1)
        fault = clean["Fault"].fillna(0).astype(int)
        repair = pd.Series(clean.index.where(fault.diff() == -1), index=clean.index).ffill()
        ok = (fault == 0) & ~((clean.index - repair) < pd.Timedelta(days=p1.RECOVERY_DAYS)) & ~clean["is_gap"]
        smooth = prob[ok].rolling(p1.SMOOTH).mean().reindex(clean.index)
        rows = clean.index[-1:] if last_only else clean.index
        X = make_sequences(feats, clean, rows, self.fit["scaler"], self.cfg["steps"])
        q = np.mean([predict_tft(m, tft_dataset(X, None, SEQ_FEATURES, CAP), CAP) for m in self.tft], axis=0)
        out = pd.DataFrame({
            "failure_probability_pct": 100 * prob[rows], "smoothed_probability_pct": 100 * smooth[rows],
            "alarm": (smooth[rows] >= self.fit["threshold"]).where(ok[rows]).astype("Int64"),
            "rul_days_lstm": np.mean([predict_seq(m, X, "rul") for m in self.lstm], axis=0),
            "rul_days_tft": q[:, 1], "rul_days_tft_p10": q[:, 0], "rul_days_tft_p90": q[:, 2]}, index=rows)
        out[["rul_days_tft", "rul_days_tft_p10", "rul_days_tft_p90"]] = out[
            ["rul_days_tft", "rul_days_tft_p10", "rul_days_tft_p90"]].clip(0, CAP)
        return out.rename_axis("Timestamp")

    def _probability(self, feats):
        f = self.fit
        if f["name"] == "rule":
            return ((f["hi"] - feats[p1.RULE_FEATURE]) / (f["hi"] - f["lo"])).clip(0, 1).fillna(0).to_numpy()
        return f["model"].predict_proba(feats[f["names"]])[:, 1]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--input", required=True)
    a.add_argument("--artifacts", default="artifacts/chiller")
    a.add_argument("--output")
    a = a.parse_args()
    res = ChillerPredictor(a.artifacts).predict(pd.read_csv(a.input), last_only=not a.output)
    print(res.tail(1).round(1).T.to_string(header=False))
    if a.output:
        res.round(3).to_csv(a.output)
