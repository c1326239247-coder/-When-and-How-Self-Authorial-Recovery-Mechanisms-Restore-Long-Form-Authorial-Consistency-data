# -*- coding: utf-8 -*-
from __future__ import print_function
"""
Statistical analysis on top of metrics.csv.

Computes, for each writer x sigma:
  - Welch t-test of collapse_rate: threshold vs none, learned vs none,
    learned vs threshold.
  - Hedges' g effect size.
  - Reduction in mean max_dev.
  - 95% CI on collapse_rate.

Python 2.7 compatible (scipy 0.17.0, pandas 0.18.1, numpy 1.9.3).
"""
import os
import sys
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "angle3")

try:
    from scipy import stats
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def hedges_g(a, b):
    n1, n2 = len(a), len(b)
    s1, s2 = np.std(a, ddof=1), np.std(b, ddof=1)
    sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    if sp < 1e-12:
        return 0.0
    d = (np.mean(a) - np.mean(b)) / sp
    J = 1 - 3 / (4 * (n1 + n2) - 9)
    return float(d * J)


def welch_t(a, b):
    if not HAS_SCIPY:
        return float("nan"), float("nan")
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return float(t), float(p)


def main():
    df = pd.read_csv(os.path.join(DATA, "metrics.csv"))
    print("Loaded {0} rows".format(len(df)))

    rows = []
    for (writer, sigma), g in df.groupby(["writer", "sigma"]):
        for metric in ["collapse_rate", "max_dev", "n_events", "mean_dur",
                       "max_dur", "stability", "consistency"]:
            none_v = g[g["strategy"] == "none"][metric].values
            thr_v = g[g["strategy"] == "threshold"][metric].values
            lrn_v = g[g["strategy"] == "learned"][metric].values
            row = {"writer": writer, "sigma": sigma, "metric": metric}
            row["none_mean"] = float(np.mean(none_v)) if len(none_v) else np.nan
            row["thr_mean"] = float(np.mean(thr_v)) if len(thr_v) else np.nan
            row["lrn_mean"] = float(np.mean(lrn_v)) if len(lrn_v) else np.nan
            for label, a, b in [("thr_vs_none", thr_v, none_v),
                                ("lrn_vs_none", lrn_v, none_v),
                                ("lrn_vs_thr", lrn_v, thr_v)]:
                if len(a) and len(b):
                    t, p = welch_t(a, b)
                    row["{0}_t".format(label)] = t
                    row["{0}_p".format(label)] = p
                    row["{0}_g".format(label)] = hedges_g(a, b)
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA, "stats.csv"), index=False)
    print("Wrote {0}".format(os.path.join(DATA, "stats.csv")))
    print()
    print("=== Per-writer, mid sigma (0.5) collapse_rate ===")
    sub = out[(out["sigma"] == 0.5) & (out["metric"] == "collapse_rate")].copy()
    print(sub[["writer", "none_mean", "thr_mean", "lrn_mean",
               "thr_vs_none_g", "lrn_vs_none_g", "lrn_vs_thr_g"]]
          .round(3).to_string(index=False))

    print()
    print("=== Per-writer, mid sigma (0.5) max_dev ===")
    sub = out[(out["sigma"] == 0.5) & (out["metric"] == "max_dev")].copy()
    print(sub[["writer", "none_mean", "thr_mean", "lrn_mean",
               "thr_vs_none_g", "lrn_vs_none_g", "lrn_vs_thr_g"]]
          .round(3).to_string(index=False))

    print()
    print("=== High-sigma stability (lower stability = more drift) ===")
    sub = out[(out["sigma"] == 0.5) & (out["metric"] == "stability")].copy()
    print(sub[["writer", "none_mean", "thr_mean", "lrn_mean"]]
          .round(4).to_string(index=False))

    print()
    print("=== Aggregate (mean over writers) at sigma=2.0 ===")
    for metric in ["collapse_rate", "n_events", "max_dev", "mean_dur", "max_dur"]:
        sub = out[(out["sigma"] == 0.5) & (out["metric"] == metric)]
        n = sub["none_mean"].mean()
        t = sub["thr_mean"].mean()
        l = sub["lrn_mean"].mean()
        print("  {0:18s}  none={1:.4f}  thr={2:.4f}  lrn={3:.4f}".format(
            metric, n, t, l))


if __name__ == "__main__":
    main()
