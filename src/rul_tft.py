"""Temporal Fusion Transformer (PyTorch Forecasting) adapted from sequence-to-sequence to sequence-to-one RUL."""
import logging
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import TorchNormalizer
from pytorch_forecasting.metrics import RMSE, QuantileLoss

from rul_lstm import DEVICE, set_seed

for name in ("lightning.pytorch", "lightning.fabric", "pytorch_lightning"):
    logging.getLogger(name).setLevel(logging.ERROR)
warnings.filterwarnings("ignore", module="lightning")
warnings.filterwarnings("ignore", module="pytorch_forecasting")
QUANTILES = [0.1, 0.5, 0.9]


def windows_to_long(X, y, names, cap):
    """Same windows as the LSTM, in the long format TimeSeriesDataSet needs.

    Each window becomes its own series: steps 0..W-1 are the observed cycles (encoder) and step W is a
    'query' row (decoder, length 1) whose target is the RUL at the LAST OBSERVED cycle.
    Observed sensors in the query row are only a copy of the last cycle: the TFT decoder never reads them.
    """
    n, w, f = X.shape
    arr = np.concatenate([X, X[:, -1:]], axis=1).reshape(-1, f)
    df = pd.DataFrame(arr, columns=[f"x_{c}" for c in names])
    df["series"] = np.repeat(np.arange(n), w + 1)
    df["step"] = np.tile(np.arange(w + 1), n)
    df["target"] = np.repeat((np.zeros(n) if y is None else y) / cap, w + 1).astype("float32")
    return df


def tft_dataset(X, y, names, cap, known=("age",)):
    w = X.shape[1]
    known = [f"x_{c}" for c in names if c in known]
    observed = [f"x_{c}" for c in names if f"x_{c}" not in known]
    return TimeSeriesDataSet(
        windows_to_long(X, y, names, cap), time_idx="step", target="target", group_ids=["series"],
        min_encoder_length=w, max_encoder_length=w, min_prediction_length=1, max_prediction_length=1,
        static_categoricals=[], static_reals=[],
        time_varying_known_reals=known, time_varying_unknown_reals=observed,   # target is NOT an input
        target_normalizer=TorchNormalizer(method="identity", center=False),
        scalers={c: None for c in known + observed},          # already scaled by RULPreprocessor
        add_relative_time_idx=True, add_target_scales=False, add_encoder_length=False)


class _History(Callback):
    def __init__(self):
        self.rows = []

    def on_train_epoch_end(self, trainer, module):
        m = trainer.callback_metrics
        self.rows.append(dict(epoch=trainer.current_epoch + 1, train_loss=float(m["train_loss_epoch"]),
                              val_loss=float(m["val_loss"]), val_rmse_scaled=float(m["val_RMSE"]),
                              lr=trainer.optimizers[0].param_groups[0]["lr"]))


def predict_tft(model, dataset, cap, batch=1024, raw=False):
    """Returns quantile predictions [n, 3] in cycles (and the raw network output if raw=True)."""
    model.eval()
    dev = next(model.parameters()).device
    out, raws = [], []
    with torch.no_grad():
        for x, _ in dataset.to_dataloader(train=False, batch_size=batch, num_workers=0):
            x = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in x.items()}
            r = model(x)
            out.append(r["prediction"][:, 0].cpu())
            if raw:
                raws.append(model.interpret_output(r, reduction="none", attention_prediction_horizon=0))
    q = np.sort(np.clip(torch.cat(out).numpy() * cap, 0, None), axis=1)     # sort = no crossing quantiles
    if not raw:
        return q
    keys = ["attention", "encoder_variables", "decoder_variables"]
    return q, {k: torch.cat([r[k].cpu() for r in raws]).numpy() for k in keys}


def train_tft(Xtr, ytr, Xva, yva, names, cfg, cap, seed=42, ckpt=None):
    set_seed(seed)
    dtr, dva = tft_dataset(Xtr, ytr, names, cap), tft_dataset(Xva, yva, names, cap)
    tl = dtr.to_dataloader(train=True, batch_size=cfg["batch"], num_workers=0)
    vl = dva.to_dataloader(train=False, batch_size=1024, num_workers=0)
    model = TemporalFusionTransformer.from_dataset(
        dtr, hidden_size=cfg["hidden"], lstm_layers=cfg["layers"], attention_head_size=cfg["heads"],
        dropout=cfg["dropout"], hidden_continuous_size=cfg["hidden_continuous"],
        learning_rate=cfg["lr"], weight_decay=cfg["weight_decay"], optimizer="adamw",
        loss=QuantileLoss(QUANTILES), output_size=len(QUANTILES), logging_metrics=nn.ModuleList([RMSE()]),
        reduce_on_plateau_patience=2, reduce_on_plateau_reduction=2.0, log_interval=-1)
    hist = _History()
    with tempfile.TemporaryDirectory() as tmp:
        best = ModelCheckpoint(tmp, monitor="val_loss", mode="min", save_top_k=1, save_weights_only=True)
        trainer = pl.Trainer(max_epochs=cfg["epochs"], accelerator="auto", devices=1, gradient_clip_val=0.5,
                             callbacks=[hist, best, EarlyStopping("val_loss", patience=cfg["patience"])],
                             logger=False, enable_progress_bar=False, enable_model_summary=False,
                             num_sanity_val_steps=0)
        t0 = time.time()
        trainer.fit(model, tl, vl)
        seconds = time.time() - t0
        state = torch.load(best.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(state)
    model.to(DEVICE)
    h = pd.DataFrame(hist.rows)
    h["val_rmse"] = h.pop("val_rmse_scaled") * cap
    b = int(h["val_loss"].idxmin())
    if ckpt:
        torch.save({"state_dict": state, "config": cfg, "feature_names": list(names),
                    "window": Xtr.shape[1], "best_epoch": b + 1}, ckpt)
    info = dict(best_epoch=b + 1, epochs_run=len(h), seconds=seconds, val_rmse=h["val_rmse"][b],
                params=sum(p.numel() for p in model.parameters()))
    return model, h, info


def load_tft(path):
    """Rebuild the TFT without any training data: a one-row dummy dataset gives the variable layout."""
    c = torch.load(path, map_location="cpu", weights_only=True)
    names, cfg = c["feature_names"], c["config"]
    dummy = tft_dataset(np.zeros((2, c["window"], len(names)), "float32"), None, names, cap=1.0)
    model = TemporalFusionTransformer.from_dataset(
        dummy, hidden_size=cfg["hidden"], lstm_layers=cfg["layers"], attention_head_size=cfg["heads"],
        dropout=cfg["dropout"], hidden_continuous_size=cfg["hidden_continuous"],
        loss=QuantileLoss(QUANTILES), output_size=len(QUANTILES), log_interval=-1)
    model.load_state_dict(c["state_dict"])
    return model.to(DEVICE).eval(), cfg
