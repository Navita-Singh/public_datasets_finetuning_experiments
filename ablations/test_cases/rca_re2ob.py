#!/usr/bin/env python3
"""
Simple metric-based root cause analysis (RCA) for RCAEval RE2-OB.

Predicts the faulty microservice for every case using robust z-scores of the
metrics in ``simple_metrics.csv`` and compares the prediction with the ground
truth encoded in the folder name.

Author
------
Navita Singh

Date
----
2026-12-02

Notes
-----
Expected folder layout::

    RE2-OB/<service>_<fault>/<run_id>/{simple_metrics.csv, inject_time.txt, ...}

for example ``RE2-OB/currencyservice_disk/2/``. The ground truth is taken
from the parent folder name (``<service>_<fault>``).

Method (BARO-style):

1. Split each metric at the fault injection time.
2. Score every metric by its largest robust z-score after injection, using the
   median and MAD of the pre-injection (normal) period.
3. Aggregate to services (maximum over the service's metrics) and rank them.

Examples
--------
>>> python rca_re2ob.py --root ~/Downloads/RE2-OB/RE2-OB
>>> python rca_re2ob.py --root ~/Downloads/RE2-OB/RE2-OB --case currencyservice_disk/2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Online Boutique services (kept for reference; service names are now parsed
# directly from the metric names).
SERVICES = [
    "adservice", "cartservice", "checkoutservice", "currencyservice",
    "emailservice", "frontend", "paymentservice", "productcatalogservice",
    "recommendationservice", "shippingservice", "redis-cart", "redis",
]

# Metric-name suffix keyword -> fault type (heuristic, used for the
# "root cause indicator").
FAULT_KEYWORDS = {
    "cpu": "cpu",
    "mem": "mem",
    "diskio": "disk",
    "latency": "delay",
    "socket": "socket",
    "error": "loss", "workload": "loss",
}


# ----------------------------------------------------------------- loading
def read_inject_time(case_dir: Path) -> float:
    """
    Read the fault injection timestamp of a case.

    Parameters
    ----------
    case_dir : pathlib.Path
        Directory of a single case containing ``inject_time.txt``.

    Returns
    -------
    float
        Injection time (first whitespace-separated token of the file).
    """
    txt = (case_dir / "inject_time.txt").read_text().strip().split()[0]
    return float(txt)


def load_metrics(case_dir: Path) -> pd.DataFrame:
    """
    Load and clean ``simple_metrics.csv`` of a case.

    Timestamps in milliseconds are converted to seconds, columns are coerced
    to numeric, and missing values are forward/back-filled (remaining NaNs
    become 0).

    Parameters
    ----------
    case_dir : pathlib.Path
        Directory of a single case containing ``simple_metrics.csv``.

    Returns
    -------
    pandas.DataFrame
        Time-sorted frame with a ``time`` column (seconds) followed by one
        numeric column per metric, e.g. ``currencyservice_cpu``.
    """
    df = pd.read_csv(case_dir / "simple_metrics.csv")
    df.columns = [c.strip() for c in df.columns]
    time_col = "time" if "time" in df.columns else df.columns[0]
    df = df.rename(columns={time_col: "time"})
    t = pd.to_numeric(df["time"], errors="coerce")
    if t.max() > 1e11:          # milliseconds -> seconds
        t = t / 1000.0
    df["time"] = t
    df = df.dropna(subset=["time"]).sort_values("time")
    num = df.drop(columns="time").apply(pd.to_numeric, errors="coerce")
    num = num.ffill().bfill().fillna(0.0)
    num.insert(0, "time", df["time"].values)
    return num


# ----------------------------------------------------------------- scoring
def metric_scores(df: pd.DataFrame, t_inject: float) -> pd.Series:
    """
    Score every metric by how abnormal it becomes after fault injection.

    A robust z-score is computed with the median and MAD (scaled by 1.4826)
    of the pre-injection period; the score is the maximum absolute z-score
    over the post-injection period.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of :func:`load_metrics` (``time`` column plus metric columns).
    t_inject : float
        Fault injection time, in the same unit as ``df["time"]``.

    Returns
    -------
    pandas.Series
        Anomaly score per metric, sorted in descending order.

    Raises
    ------
    ValueError
        If there are fewer than 5 samples before, or no samples after,
        the injection time.

    Notes
    -----
    The scale is floored at the larger of the pre-injection MAD, the
    pre-injection standard deviation and 5% of the metric's full range.
    This prevents flat or zero-baseline metrics (e.g. ``*_error``) from
    producing astronomically large z-scores.
    """
    pre = df[df["time"] < t_inject].drop(columns="time")
    post = df[df["time"] >= t_inject].drop(columns="time")
    if len(pre) < 5 or len(post) < 1:
        raise ValueError("not enough data before/after injection")

    med = pre.median()
    mad = (pre - med).abs().median() * 1.4826
    std = pre.std().fillna(0.0)
    full = pd.concat([pre, post])
    rng = (full.max() - full.min()).fillna(0.0)
    # Floor the scale at 5% of the metric's full range, so flat / zero-baseline
    # metrics (e.g. *_error) cannot produce astronomically large z-scores.
    scale = np.maximum.reduce([mad.values, std.values, 0.05 * rng.values,
                               np.full(len(mad), 1e-9)])
    z = (post - med).abs() / pd.Series(scale, index=pre.columns)
    return z.max().sort_values(ascending=False)


def service_of(metric: str):
    """
    Extract the service name from a metric name.

    Parameters
    ----------
    metric : str
        Metric column name of the form ``<service>_<metric>``.

    Returns
    -------
    str or None
        Lower-cased service name (everything before the last underscore),
        or None if the name contains no underscore.

    Examples
    --------
    >>> service_of("currencyservice_cpu")
    'currencyservice'
    >>> service_of("frontend-external_error")
    'frontend-external'
    """
    return metric.rsplit("_", 1)[0].lower() if "_" in metric else None


def fault_of(metric: str) -> str:
    """
    Infer the fault type implied by a metric name.

    Only the suffix after the last underscore is inspected (``cpu``,
    ``diskio``, ``latency-50``, ...), never the service name; otherwise e.g.
    ``recommendationservice`` would match the substring ``io``.

    Parameters
    ----------
    metric : str
        Metric column name of the form ``<service>_<metric>``.

    Returns
    -------
    str
        One of ``cpu``, ``mem``, ``disk``, ``delay``, ``socket``, ``loss``,
        or ``unknown`` when no keyword matches.
    """
    suffix = metric.rsplit("_", 1)[-1].lower()
    for kw, fault in FAULT_KEYWORDS.items():
        if kw in suffix:
            return fault
    return "unknown"


def rank_root_causes(scores: pd.Series):
    """
    Aggregate metric scores to services and rank them.

    Each service receives the score of its most anomalous metric.

    Parameters
    ----------
    scores : pandas.Series
        Anomaly score per metric (output of :func:`metric_scores`).

    Returns
    -------
    list of tuple
        ``(service, score, top_metric)`` tuples sorted by descending score.
        Metrics without a parsable service name are skipped.
    """
    rows = {}
    for metric, sc in scores.items():
        svc = service_of(metric)
        if svc is None:                # skip node-level / unknown metrics
            continue
        if svc not in rows or sc > rows[svc][0]:
            rows[svc] = (sc, metric)
    ranked = sorted(rows.items(), key=lambda kv: kv[1][0], reverse=True)
    return [(svc, sc, m) for svc, (sc, m) in ranked]


# ------------------------------------------------------------- evaluation
def run_case(case_dir: Path, root: Path) -> dict:
    """
    Run RCA on one case and compare the prediction with the ground truth.

    Parameters
    ----------
    case_dir : pathlib.Path
        Case directory, e.g. ``<root>/currencyservice_disk/2``. The ground
        truth is parsed from the parent folder name ``<service>_<fault>``.
    root : pathlib.Path
        Dataset root, used to report a relative case path.

    Returns
    -------
    dict
        Keys: ``case``, ``gt_service``, ``gt_fault``, ``pred_service``,
        ``pred_metric``, ``pred_fault``, ``gt_rank`` (1-based rank of the true
        service, None if absent) and ``top5`` (five best-ranked services).
    """
    gt_service, gt_fault = case_dir.parent.name.rsplit("_", 1)
    df = load_metrics(case_dir)
    ranked = rank_root_causes(metric_scores(df, read_inject_time(case_dir)))
    services = [r[0] for r in ranked]
    top_metric = ranked[0][2]
    return {
        "case": str(case_dir.relative_to(root)),
        "gt_service": gt_service,
        "gt_fault": gt_fault,
        "pred_service": services[0],
        "pred_metric": top_metric,
        "pred_fault": fault_of(top_metric),
        "gt_rank": services.index(gt_service) + 1 if gt_service in services else None,
        "top5": services[:5],
    }


def main():
    """
    Command-line entry point.

    Runs RCA on one case (``--case``) or on every case under ``--root``,
    prints a per-case OK/ERR line, then Top-k accuracy, MRR@5, heuristic
    fault-type accuracy and per-fault Top-1 accuracy. Per-case results are
    written to the CSV given by ``--out``.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to the RE2-OB folder")
    ap.add_argument("--case", help="optional, e.g. currencyservice_disk/2")
    ap.add_argument("--out", default="rca_results.csv")
    args = ap.parse_args()
    root = Path(args.root)

    if args.case:
        case_dirs = [root / args.case]
    else:
        case_dirs = sorted(p.parent for p in root.glob("*/*/simple_metrics.csv"))
    print(f"Found {len(case_dirs)} cases\n")

    results = []
    for cd in case_dirs:
        try:
            r = run_case(cd, root)
        except Exception as e:
            print(f"[skip] {cd}: {e}")
            continue
        results.append(r)
        ok = "OK " if r["pred_service"] == r["gt_service"] else "ERR"
        print(f"[{ok}] {r['case']:<40} truth={r['gt_service']}/{r['gt_fault']:<7} "
              f"pred={r['pred_service']}/{r['pred_fault']:<7} (metric: {r['pred_metric']})")

    res = pd.DataFrame(results)
    if res.empty:
        return
    res.to_csv(args.out, index=False)

    print("\n=========== Summary ===========")
    print(f"Top-1 service accuracy : {(res.gt_rank == 1).mean():.3f}")
    print(f"Top-3 service accuracy : {(res.gt_rank <= 3).mean():.3f}")
    print(f"Top-5 service accuracy : {(res.gt_rank <= 5).mean():.3f}")
    avg5 = res.gt_rank.apply(lambda r: 1 / r if r and r <= 5 else 0).mean()
    print(f"MRR@5                  : {avg5:.3f}")
    print(f"Fault-type accuracy    : {(res.pred_fault == res.gt_fault).mean():.3f} (heuristic)")
    print("\nTop-1 accuracy per fault type:")
    print(res.assign(hit=res.gt_rank == 1).groupby("gt_fault")["hit"].mean().round(3))
    print(f"\nPer-case results saved to {args.out}")


if __name__ == "__main__":
    main()
