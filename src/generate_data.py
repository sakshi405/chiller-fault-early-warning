"""
generate_data.py - Synthetic HVAC chiller sensor data for the predictive-maintenance assignment.

Written with AI assistance (Claude), reviewed and adapted by the author.
Fully reproducible: the same --seed always produces the identical CSV.

Usage (from the project root):
    python src/generate_data.py --seed 42

Outputs (in data/):
    chiller_sensor_data.csv      - the dataset used for modelling (contains realistic data-quality issues)
    generator_truth_events.csv   - ORACLE info about the simulated events (drift start, type ...).
                                   Used ONLY to sanity-check the generator. NEVER use it for
                                   features, labels or model selection - that would be leakage.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STEPS_PER_DAY = 96          # 24 h * 4 readings per hour (15-minute interval)
STEPS_PER_HOUR = 4


# ----------------------------------------------------------------------------
# 1. Configuration - every "magic number" lives here so it can be changed live
# ----------------------------------------------------------------------------
@dataclass
class Config:
    start: str = "2026-01-01 00:00"
    end: str = "2026-12-31 23:45"
    n_faults: int = 10
    n_benign_drifts: int = 2          # degradation that is fixed by routine service -> NO fault
    drift_days: tuple = (8, 21)       # how long sensors drift before a fault (P-F interval)
    fault_hours: tuple = (12, 48)     # how long Fault = 1 lasts once the fault starts
    capacity_kw: float = 2600.0       # rated cooling capacity (thermal kW)
    seed: int = 42


# Fault types: each one leaves a different "fingerprint" on the sensors.
# Values are the effect at full severity (s = 1).
FAULT_SIGNATURES = {
    #                     COP loss  supply +C  indoor +C  load +%  vibration +mm/s
    "condenser_fouling": dict(cop=0.25, supply=0.6, indoor=0.3, load=4.0, vib=0.4),
    "refrigerant_leak":  dict(cop=0.20, supply=2.0, indoor=0.9, load=8.0, vib=0.3),
    "bearing_wear":      dict(cop=0.07, supply=0.2, indoor=0.1, load=1.0, vib=2.8),
}


# ----------------------------------------------------------------------------
# 2. Helpers
# ----------------------------------------------------------------------------
def ar1_noise(n: int, phi: float, sd: float, rng: np.random.Generator) -> np.ndarray:
    """AR(1) process x_t = phi * x_{t-1} + e_t, scaled so its long-run std is `sd`.

    phi close to 1 -> slow, persistent wander (e.g. multi-day weather spells).
    """
    innov_sd = sd * np.sqrt(1 - phi ** 2)     # stationary variance = innov_var / (1 - phi^2)
    e = rng.normal(0, innov_sd, n)
    x = np.empty(n)
    x[0] = rng.normal(0, sd)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


# ----------------------------------------------------------------------------
# 3. Healthy operating conditions (environment + building usage)
# ----------------------------------------------------------------------------
def simulate_environment(idx: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(idx)
    doy = idx.dayofyear.to_numpy()
    hour = idx.hour.to_numpy() + idx.minute.to_numpy() / 60
    dow = idx.dayofweek.to_numpy()             # 0 = Monday

    # Outdoor temperature = annual cycle + daily cycle + persistent weather + sensor noise
    annual = 31.0 + 5.0 * np.sin(2 * np.pi * (doy - 46) / 365)     # warmest around mid-May
    daily = 3.5 * np.cos(2 * np.pi * (hour - 15) / 24)               # warmest at 15:00
    weather = ar1_noise(n, phi=0.995, sd=1.5, rng=rng)               # ~2-day memory
    t_out = annual + daily + weather + rng.normal(0, 0.15, n)

    # Relative humidity falls as temperature rises
    humidity = 68 - 1.3 * (t_out - 30) + ar1_noise(n, 0.99, 3.0, rng) + rng.normal(0, 1.0, n)
    humidity = np.clip(humidity, 25, 98)

    # Building occupancy: weekdays 08-20 full, Saturday 09-14 half, otherwise empty
    weekday_on = (dow < 5) & (hour >= 8) & (hour < 20)
    saturday_on = (dow == 5) & (hour >= 9) & (hour < 14)
    occupancy = np.where(weekday_on, 1.0, np.where(saturday_on, 0.5, 0.0))

    # Chiller load (% of capacity) driven by heat outside + people/equipment inside
    load = 25 + 2.2 * (t_out - 24) + 25 * occupancy + rng.normal(0, 2.0, n)

    return pd.DataFrame({"t_out": t_out, "humidity": humidity,
                         "occupancy": occupancy, "load": load}, index=idx)


# ----------------------------------------------------------------------------
# 4. Plan the degradation events (when, what type, how long)
# ----------------------------------------------------------------------------
def plan_events(cfg: Config, idx: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n_days = len(idx) / STEPS_PER_DAY
    # Spread fault onsets across the year (leave ~30 days of history at the start),
    # then jitter them so the spacing is irregular.
    centres = np.linspace(30, n_days - 15, cfg.n_faults)
    onset_days = centres + rng.uniform(-5, 5, cfg.n_faults)

    types = list(FAULT_SIGNATURES)
    fault_types = [types[i % len(types)] for i in range(cfg.n_faults)]
    rng.shuffle(fault_types)

    events = []
    for k, (d, ftype) in enumerate(zip(onset_days, fault_types)):
        onset = int(round(d * STEPS_PER_DAY))
        drift = int(rng.uniform(*cfg.drift_days) * STEPS_PER_DAY)
        dur = int(rng.uniform(*cfg.fault_hours) * STEPS_PER_HOUR)
        events.append(dict(kind="fault", type=ftype, drift_start=onset - drift,
                           onset=onset, end=onset + dur,          # Fault = 1 on [onset, end)
                           shape=rng.uniform(1.5, 3.0), peak=1.0))

    # Benign drifts: partial degradation inside quiet gaps, fixed before any fault happens.
    gaps = []
    for a, b in zip(events[:-1], events[1:]):
        free_start, free_end = a["end"] + 2 * STEPS_PER_DAY, b["drift_start"] - 2 * STEPS_PER_DAY
        if free_end - free_start >= 7 * STEPS_PER_DAY:
            gaps.append((free_start, free_end))
    chosen = rng.choice(len(gaps), size=min(cfg.n_benign_drifts, len(gaps)), replace=False)
    for g in sorted(chosen):
        free_start, free_end = gaps[g]
        length = int(rng.uniform(4, 6) * STEPS_PER_DAY)
        start = int(rng.integers(free_start, free_end - length))
        events.append(dict(kind="benign", type=str(rng.choice(types)), drift_start=start,
                           onset=start + length, end=start + length,   # no Fault rows
                           shape=rng.uniform(1.5, 3.0), peak=rng.uniform(0.35, 0.5)))

    return pd.DataFrame(events).sort_values("drift_start").reset_index(drop=True)


def severity_tracks(events: pd.DataFrame, n: int, rng: np.random.Generator):
    """Per-fault-type severity s(t) in [0, ~1.2] plus the binary Fault column.

    Before a fault: s rises as ((t - start) / (onset - start)) ** shape  -> slow at first,
    then accelerating (the classic P-F degradation curve). During the fault s stays high.
    After repair it resets to 0 (the chiller is healthy again).
    """
    sev = {t: np.zeros(n) for t in FAULT_SIGNATURES}
    fault = np.zeros(n, dtype=int)
    for ev in events.itertuples():
        frac = np.linspace(0, 1, ev.onset - ev.drift_start, endpoint=False)
        sev[ev.type][ev.drift_start:ev.onset] = ev.peak * frac ** ev.shape
        if ev.kind == "fault":
            sev[ev.type][ev.onset:ev.end] = 1.1 + rng.normal(0, 0.05, ev.end - ev.onset)
            fault[ev.onset:ev.end] = 1
    return sev, fault


# ----------------------------------------------------------------------------
# 5. Physics: turn conditions + severity into sensor readings
# ----------------------------------------------------------------------------
def simulate_sensors(env: pd.DataFrame, sev: dict, cfg: Config, rng: np.random.Generator):
    n = len(env)
    t_out, load = env["t_out"].to_numpy(), env["load"].to_numpy()

    def total(effect):   # combined effect of all fault types at time t
        return sum(FAULT_SIGNATURES[t][effect] * sev[t] for t in FAULT_SIGNATURES)

    load = np.clip(load + total("load"), 15, 100)

    # Healthy COP: worse when it's hot outside (more work to reject heat) and
    # best near ~70 % load (part-load efficiency curve). Degradation reduces it.
    cop_healthy = 5.6 - 0.07 * (t_out - 28) - 0.8 * ((load - 70) / 50) ** 2
    cop = cop_healthy * (1 - total("cop"))

    cooling_kw = cfg.capacity_kw * load / 100
    power = cooling_kw / cop                                # energy balance: P = Q / COP

    indoor = 23.8 + 0.06 * (t_out - 30) + total("indoor") + rng.normal(0, 0.2, n)
    supply = 13.8 + 0.01 * (load - 50) + total("supply") + rng.normal(0, 0.15, n)
    ret = indoor - 1.8 + 0.01 * (load - 50) + rng.normal(0, 0.2, n)
    vib = 0.8 + 0.004 * load + total("vib") + np.abs(rng.normal(0, 0.08, n))

    return pd.DataFrame({
        "Outdoor_Temp_C": t_out,
        "Indoor_Temp_C": indoor,
        "Humidity_%": env["humidity"].to_numpy(),
        "Chiller_Load_%": load,
        "Supply_Air_Temp_C": supply,
        "Return_Air_Temp_C": ret,
        "Power_kW": power * (1 + rng.normal(0, 0.01, n)),   # 1 % meter noise
        "COP": cop + rng.normal(0, 0.08, n),
        "Vibration_mm_s": vib,
    }, index=env.index)


# ----------------------------------------------------------------------------
# 6. Real-world data problems (all injected INDEPENDENTLY of faults)
# ----------------------------------------------------------------------------
def inject_issues(df: pd.DataFrame, events: pd.DataFrame, rng: np.random.Generator):
    df = df.copy()
    sensors = [c for c in df.columns if c not in ("Timestamp", "Fault")]
    n = len(df)
    log = {}

    # (a) Outliers: rare spikes of 6-10 standard deviations, plus 3 power-meter zero readings
    n_out = 0
    for col in sensors:
        pos = rng.choice(n, size=int(0.0005 * n), replace=False)
        sd = df[col].std()
        df.loc[pos, col] += rng.choice([-1, 1], len(pos)) * rng.uniform(6, 10, len(pos)) * sd
        n_out += len(pos)
    zero_pos = rng.choice(n, 3, replace=False)
    df.loc[zero_pos, "Power_kW"] = 0.0
    df["Humidity_%"] = df["Humidity_%"].clip(0, 100)       # a humidity sensor can't exceed 100 %
    log["outliers_injected"] = n_out + 3

    # (b) Missing values: ~0.4 % random per sensor + one 8-hour vibration-sensor dropout
    for col in sensors:
        df.loc[rng.choice(n, size=int(0.004 * n), replace=False), col] = np.nan
    start = int(rng.integers(40 * STEPS_PER_DAY, 300 * STEPS_PER_DAY))
    df.loc[start:start + 8 * STEPS_PER_HOUR - 1, "Vibration_mm_s"] = np.nan
    log["vibration_dropout_start"] = str(df.loc[start, "Timestamp"])

    # (c) Timestamp gaps: logger offline for 3 hours and for 30 hours (rows removed).
    #     Gaps are kept away from Fault rows so no fault onset is lost.
    busy = np.zeros(n, dtype=bool)
    for ev in events.itertuples():
        busy[max(ev.onset - STEPS_PER_DAY, 0):ev.end + STEPS_PER_DAY] = True
    drop = []
    for hours in (3, 30):
        length = hours * STEPS_PER_HOUR
        while True:
            s = int(rng.integers(STEPS_PER_DAY, n - length - STEPS_PER_DAY))
            if not busy[s:s + length].any():
                break
        busy[s:s + length] = True
        drop.extend(range(s, s + length))
        log[f"gap_{hours}h_start"] = str(df.loc[s, "Timestamp"])
    df = df.drop(index=drop)

    # (d) Duplicates: the logger re-sends 6 readings
    dup = df.sample(6, random_state=int(rng.integers(1e9)))
    df = pd.concat([df, dup]).sort_values("Timestamp", kind="stable").reset_index(drop=True)
    log["duplicate_rows"] = 6
    return df, log


def round_like_sample(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["Outdoor_Temp_C", "Indoor_Temp_C", "Supply_Air_Temp_C", "Return_Air_Temp_C"]:
        df[col] = df[col].round(1)
    for col in ["Humidity_%", "Chiller_Load_%", "Power_kW"]:
        df[col] = df[col].round(0)
    for col in ["COP", "Vibration_mm_s"]:
        df[col] = df[col].round(2)
    return df


# ----------------------------------------------------------------------------
# 7. Main
# ----------------------------------------------------------------------------
def generate(cfg: Config):
    rng = np.random.default_rng(cfg.seed)
    idx = pd.date_range(cfg.start, cfg.end, freq="15min")

    env = simulate_environment(idx, rng)
    events = plan_events(cfg, idx, rng)
    sev, fault = severity_tracks(events, len(idx), rng)
    sensors = simulate_sensors(env, sev, cfg, rng)

    df = sensors.reset_index(names="Timestamp")
    df["Fault"] = fault
    df, log = inject_issues(df, events, rng)
    df = round_like_sample(df)

    # Human-readable event table (oracle information, for sanity checks only)
    for col in ["drift_start", "onset", "end"]:
        events[col] = idx[np.minimum(events[col], len(idx) - 1)]
    return df, events, log


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-faults", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=Path("data"))
    args = p.parse_args()

    cfg = Config(seed=args.seed, n_faults=args.n_faults)
    df, events, log = generate(cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "chiller_sensor_data.csv", index=False)
    events.to_csv(args.out_dir / "generator_truth_events.csv", index=False)

    print(f"rows: {len(df):,}  |  {df['Timestamp'].min()} -> {df['Timestamp'].max()}")
    print(f"Fault = 1 rows: {df['Fault'].sum():,} ({df['Fault'].mean():.2%})")
    print(f"fault events: {(events['kind'] == 'fault').sum()}, benign drifts: {(events['kind'] == 'benign').sum()}")
    for k, v in log.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
