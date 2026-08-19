# -*- coding: utf-8 -*-
from __future__ import print_function
"""
Main driver for Angle 3.

Runs 3 writers x 3 perturbations x 3 strategies x 5 seeds = 135 trajectories
of length 2000 ODE steps (20 seconds at dt=0.01), then dumps per-run
trajectories to .npz and a flat metrics.csv.

Python 2.7 compatible (numpy 1.9.3).

Usage:
    python run_angle3.py [--quick]
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from writer_profiles import WRITERS, DIM_NAMES  # noqa
from simulator import simulate, topic_forcing_factory  # noqa
from recovery import (  # noqa
    none_recovery, threshold_recovery, learned_recovery_factory,
    LearnedPredictor, EPS_COLLAPSE, EPS_RECOVER,
)

WRITERS_LIST = list(WRITERS.keys())
SIGMA_LEVELS = [0.5, 5.0, 20.0]   # gentle, moderate, extreme
STRATEGIES = ["none", "threshold", "learned"]
N_STEPS = 2000
DT = 0.01
N_SEEDS = 5


def make_topic_forcing(T_core):
    """A 'contemporary' topic context: same author but D7 forced to 1.0"""
    C = T_core.copy()
    C[6] = 1.0
    return topic_forcing_factory(C, T_core, amplitude=0.03, period=300.0)


def run_one(writer_name, sigma, strategy, seed, n_steps=N_STEPS, dt=DT):
    p = WRITERS[writer_name]
    T_core = p["T_core"]
    rng = np.random.RandomState(seed)
    F_ext = make_topic_forcing(T_core)

    if strategy == "none":
        rec = none_recovery
    elif strategy == "threshold":
        rec = threshold_recovery
    elif strategy == "learned":
        pred = LearnedPredictor(n=7, window=80, forgetting=0.95)
        rec = learned_recovery_factory(pred)
    else:
        raise ValueError(strategy)

    ctx = {
        "K_base": p["K"].copy(), "D_base": p["D"].copy(),
        "T_core": T_core, "eps": EPS_COLLAPSE, "eps_recover": EPS_RECOVER,
        "rng": rng, "dt": dt,
    }

    def rec_wrapped(T, V, t, K_eff, D_eff, _ctx):
        return rec(T, V, t, K_eff, D_eff, ctx)

    out = simulate(
        T_core, p["K"], p["M"], p["D"],
        n_steps=n_steps, dt=dt, sigma=sigma,
        F_ext_fn=F_ext, rng=rng, recovery_fn=rec_wrapped,
    )
    out["T_core"] = T_core
    out["writer"] = writer_name
    out["sigma"] = sigma
    out["strategy"] = strategy
    out["seed"] = seed
    return out


def collapse_events(dev, eps=EPS_COLLAPSE, eps_rec=EPS_RECOVER):
    """Return list of (start, end) for each contiguous collapse event.
    A collapse starts when dev > eps and ends when dev < eps_rec.
    """
    events = []
    in_event = False
    start = 0
    for i, d in enumerate(dev):
        if not in_event and d > eps:
            in_event = True
            start = i
        elif in_event and d < eps_rec:
            in_event = False
            events.append((start, i))
    if in_event:
        events.append((start, len(dev) - 1))
    return events


def compute_metrics(out):
    T = out["T"]
    V = out["V"]
    dev = out["dev"]
    n = len(dev)
    T_core = out["T_core"]

    # Standard 4 indicators (from original paper)
    cos_list = []
    for i in range(n):
        nT = np.linalg.norm(T[i])
        nTc = np.linalg.norm(T_core)
        cos_list.append(np.dot(T[i], T_core) / (nT * nTc + 1e-9))
    consistency = float(np.mean(cos_list))
    stability = float(1.0 - np.mean(np.var(T, axis=0)))

    if n > 1:
        d4 = T[:, 3]
        d4m = d4.mean()
        num = np.sum((d4[:-1] - d4m) * (d4[1:] - d4m))
        den = np.sum((d4 - d4m) ** 2) + 1e-9
        coherence = float(num / den)
    else:
        coherence = 0.0

    acc = np.mean(T[:, :3], axis=0)
    n_acc = np.linalg.norm(acc)
    n_Tc = np.linalg.norm(T_core[:3])
    accuracy = float(np.dot(acc, T_core[:3]) / (n_acc * n_Tc + 1e-9))

    # Angle-3 specific metrics
    events = collapse_events(dev)
    n_events = len(events)
    durations = [(e - s) for (s, e) in events]
    mean_dur = float(np.mean(durations)) if durations else 0.0
    max_dur = int(np.max(durations)) if durations else 0
    in_collapse = int(np.sum(dev > EPS_COLLAPSE))
    collapse_rate = float(in_collapse) / n
    max_dev = float(np.max(dev))
    mean_dev = float(np.mean(dev))
    p99_dev = float(np.percentile(dev, 99))
    mean_recovery_time = mean_dur
    if n > 2 * n // 3:
        post_rec_var = float(np.var(T[2 * n // 3:]))
    else:
        post_rec_var = float(np.var(T))
    trigger_count = sum(
        1 for r in out["recovery_log"]
        if r.get("event", "").startswith("enter")
    )

    return {
        "consistency": consistency,
        "stability": stability,
        "coherence": coherence,
        "accuracy": accuracy,
        "n_events": n_events,
        "mean_dur": mean_dur,
        "max_dur": max_dur,
        "collapse_rate": collapse_rate,
        "max_dev": max_dev,
        "mean_dev": mean_dev,
        "p99_dev": p99_dev,
        "mean_recovery_time": mean_recovery_time,
        "post_rec_var": post_rec_var,
        "trigger_count": trigger_count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="1 seed only")
    parser.add_argument("--n_steps", type=int, default=N_STEPS)
    args = parser.parse_args()

    n_seeds = 1 if args.quick else N_SEEDS
    n_steps = args.n_steps

    out_dir = os.path.join(os.path.dirname(HERE), "data", "angle3")
    traj_dir = os.path.join(out_dir, "trajectories")
    if not os.path.exists(out_dir): os.makedirs(out_dir)
    if not os.path.exists(traj_dir): os.makedirs(traj_dir)

    rows = []
    summary = {
        "n_steps": n_steps, "dt": DT, "n_seeds": n_seeds,
        "sigma_levels": SIGMA_LEVELS, "writers": WRITERS_LIST,
        "strategies": STRATEGIES,
    }

    for writer in WRITERS_LIST:
        for sigma in SIGMA_LEVELS:
            for strategy in STRATEGIES:
                for seed in range(n_seeds):
                    tag = "{0}_s{1}_strat-{2}_seed{3}".format(
                        writer, sigma, strategy, seed)
                    sys.stdout.write("[{0}] ".format(tag))
                    sys.stdout.flush()
                    out = run_one(writer, sigma, strategy, seed,
                                  n_steps=n_steps)
                    metrics = compute_metrics(out)
                    row = {
                        "writer": writer, "sigma": sigma,
                        "strategy": strategy, "seed": seed,
                    }
                    row.update(metrics)
                    rows.append(row)
                    rec_arr = np.zeros((0, 3))
                    if out["recovery_log"]:
                        rec_arr = np.array([
                            (r.get("t", -1), r.get("dev", np.nan),
                             r.get("dev_pred", np.nan))
                            for r in out["recovery_log"]
                        ], dtype=float)
                    np.savez_compressed(
                        os.path.join(traj_dir, "{0}.npz".format(tag)),
                        T=out["T"], V=out["V"], dev=out["dev"],
                        T_core=out["T_core"], recovery_log=rec_arr,
                    )
                    print("events={0} maxdev={1:.3f}".format(
                        row["n_events"], metrics["max_dev"]))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nWrote {0} rows to {1}".format(
        len(df), os.path.join(out_dir, "metrics.csv")))
    print(df.groupby(["writer", "sigma", "strategy"])[
        ["collapse_rate", "n_events", "max_dev", "max_dur"]
    ].mean().round(4))


if __name__ == "__main__":
    main()
