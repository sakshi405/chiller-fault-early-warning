"""LSTM regressor and its training loop (plain PyTorch)."""
import copy
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class LSTMRegressor(nn.Module):
    """window [B, T, F] -> stacked LSTM -> hidden state at the last cycle -> dense head -> RUL / cap"""

    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2, head=32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout),
                                  nn.Linear(hidden, head), nn.ReLU(), nn.Linear(head, 1))

    def forward(self, x):
        out, _ = self.lstm(x)                 # [B, T, H]
        return self.head(out[:, -1]).squeeze(-1)   # [B]


def predict_lstm(model, X, cap, batch=2048):
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        p = [model(torch.as_tensor(X[i:i + batch], device=dev)).cpu() for i in range(0, len(X), batch)]
    return np.clip(torch.cat(p).numpy() * cap, 0, None)


def train_lstm(Xtr, ytr, Xva, yva, cfg, cap, seed=42, ckpt=None, verbose=False):
    """Adam-W + Huber loss + LR schedule + early stopping. Returns (best model, history, info)."""
    set_seed(seed)
    model = LSTMRegressor(Xtr.shape[2], cfg["hidden"], cfg["layers"], cfg["dropout"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss_fn = nn.HuberLoss(delta=0.2)         # target is RUL / cap, so 0.2 = 25 cycles when cap = 125
    ds = TensorDataset(torch.as_tensor(Xtr), torch.as_tensor(ytr / cap))
    dl = DataLoader(ds, cfg["batch"], shuffle=True, generator=torch.Generator().manual_seed(seed))
    Xv, yv = torch.as_tensor(Xva, device=DEVICE), torch.as_tensor(yva / cap, device=DEVICE)

    best, best_state, best_epoch, hist, t0 = np.inf, None, 0, [], time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(Xv[i:i + 4096]) for i in range(0, len(Xv), 4096)])
            vloss = loss_fn(pv, yv).item()
            vrmse = torch.sqrt(((pv - yv) ** 2).mean()).item() * cap
        sched.step(vloss)
        hist.append(dict(epoch=epoch, train_loss=total / len(ds), val_loss=vloss, val_rmse=vrmse,
                         lr=opt.param_groups[0]["lr"]))
        if verbose:
            print(f"epoch {epoch:2d} | train {hist[-1]['train_loss']:.5f} | val {vloss:.5f} | val RMSE {vrmse:.2f}")
        if vloss < best - 1e-6:
            best, best_epoch, best_state = vloss, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    if ckpt:
        torch.save({"state_dict": best_state, "n_features": Xtr.shape[2], "config": cfg,
                    "best_epoch": best_epoch}, ckpt)
    info = dict(best_epoch=best_epoch, epochs_run=epoch, seconds=time.time() - t0,
                val_rmse=hist[best_epoch - 1]["val_rmse"],
                params=sum(p.numel() for p in model.parameters()))
    return model, pd.DataFrame(hist), info


def load_lstm(path):
    c = torch.load(path, map_location="cpu", weights_only=True)
    model = LSTMRegressor(c["n_features"], c["config"]["hidden"], c["config"]["layers"], c["config"]["dropout"])
    model.load_state_dict(c["state_dict"])
    return model.to(DEVICE).eval(), c["config"]
