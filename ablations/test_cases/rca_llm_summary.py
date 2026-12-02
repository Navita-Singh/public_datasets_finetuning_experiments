#!/usr/bin/env python3
"""
Compress RCAEval RE2-OB metrics into an LLM-ready summary for 5-Whys analysis.

For every metric in ``simple_metrics.csv`` the script computes min, max, std
(and mean) separately for the *normal* (pre-injection) and *fault*
(post-injection) periods, downsamples both periods to a few points, and
renders everything as a compact prompt. Optionally it calls the Anthropic API
and stores the model's answer so it can be scored with ``score_five_whys.py``.

Author
------
Navita Singh

Date
----
2026-12-02

Notes
-----
* The ground truth (parent folder name) is stored in the summary JSON for
  scoring but is **never** written into the prompt.
* Pre and post periods are downsampled separately, so the (usually short)
  fault window keeps its resolution.

Examples
--------
>>> python rca_llm_summary.py --root ~/Downloads/RE2-OB/RE2-OB --case currencyservice_disk/2
>>> python rca_llm_summary.py --root ... --case currencyservice_disk/2 --call
>>> python rca_llm_summary.py --root ... --top-k 25      # all cases, 25 most anomalous metrics
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from rca_re2ob import load_metrics, metric_scores, read_inject_time, service_of

STATS = ("min", "max", "std", "mean")


# ------------------------------------------------------------------ helpers
def _sig(x, n: int = 4):
    """
    Round to ``n`` significant figures (keeps the prompt short).

    Parameters
    ----------
    x : float
        Value to round.
    n : int, default 4
        Number of significant figures.

    Returns
    -------
    float or None
        Rounded value, or None if ``x`` is NaN/inf.
    """
    x = float(x)
    return float(f"{x:.{n}g}") if np.isfinite(x) else None


def downsample(frame: pd.DataFrame, n_bins: int):
    """
    Downsample a period to at most ``n_bins`` points (mean per equal-width time bin).

    Parameters
    ----------
    frame : pandas.DataFrame
        Slice of the metrics frame with a ``time`` column.
    n_bins : int
        Maximum number of output points.

    Returns
    -------
    values : pandas.DataFrame
        One row per bin, one column per metric (``time`` removed).
    times : list of float
        Mean timestamp of each bin.
    """
    if len(frame) == 0:
        return frame.drop(columns="time"), []
    if len(frame) <= n_bins:
        bins = np.arange(len(frame))
    else:
        bins = pd.cut(frame["time"], n_bins, labels=False).to_numpy()
    grouped = frame.groupby(bins)
    values = grouped.mean().drop(columns="time")
    return values, grouped["time"].mean().tolist()


def _phase_stats(frame: pd.DataFrame) -> dict:
    """
    Compute min, max, std and mean of every metric over one period.

    Parameters
    ----------
    frame : pandas.DataFrame
        Period slice with a ``time`` column.

    Returns
    -------
    dict
        ``{metric: {"min": .., "max": .., "std": .., "mean": ..}}``.
    """
    agg = frame.drop(columns="time").agg(list(STATS))
    return {c: {s: _sig(agg.loc[s, c]) for s in STATS} for c in agg.columns}


# ------------------------------------------------------------------ summary
def summarize_case(case_dir: Path, root: Path, n_bins: int = 8, top_k: int = 0) -> dict:
    """
    Build the JSON-serialisable summary of one case.

    Parameters
    ----------
    case_dir : pathlib.Path
        Case directory, e.g. ``<root>/currencyservice_disk/2``.
    root : pathlib.Path
        Dataset root (used for the relative case id).
    n_bins : int, default 8
        Downsampled points per period (pre and post each).
    top_k : int, default 0
        If > 0, keep only the ``top_k`` metrics with the highest anomaly
        score; 0 keeps all metrics.

    Returns
    -------
    dict
        Keys: ``case``, ``ground_truth``, ``inject_time``, ``pre_offsets_s``,
        ``post_offsets_s``, ``n_metrics_total``, ``n_metrics_shown`` and
        ``metrics`` (per metric: ``service``, ``pre``, ``post``, ``z``,
        ``series_pre``, ``series_post``).
    """
    df = load_metrics(case_dir)
    t0 = read_inject_time(case_dir)
    pre, post = df[df["time"] < t0], df[df["time"] >= t0]
    z = metric_scores(df, t0)

    pre_stats, post_stats = _phase_stats(pre), _phase_stats(post)
    pre_ds, pre_t = downsample(pre, n_bins)
    post_ds, post_t = downsample(post, n_bins)

    names = list(z.index[:top_k]) if top_k > 0 else [c for c in df.columns if c != "time"]
    metrics = {
        m: {
            "service": service_of(m),
            "pre": pre_stats[m],
            "post": post_stats[m],
            "z": _sig(z[m]),
            "series_pre": [_sig(v) for v in pre_ds[m]],
            "series_post": [_sig(v) for v in post_ds[m]],
        }
        for m in names
    }
    gt_service, gt_fault = case_dir.parent.name.rsplit("_", 1)
    return {
        "case": str(case_dir.relative_to(root)),
        "ground_truth": {"service": gt_service, "fault": gt_fault},
        "inject_time": t0,
        "pre_offsets_s": [round(t - t0) for t in pre_t],
        "post_offsets_s": [round(t - t0) for t in post_t],
        "n_metrics_total": df.shape[1] - 1,
        "n_metrics_shown": len(metrics),
        "metrics": dict(sorted(metrics.items())),
    }


# ------------------------------------------------------------------- prompt
PROMPT_HEAD = """You are a Site Reliability Engineer doing a 5-Whys root cause analysis of a fault \
injected into the Online Boutique microservice application (Kubernetes).

## Data
Metrics were collected before ("pre", normal behaviour) and after ("post", fault active) the fault was \
injected at t=0. For each metric you get min / max / std for both periods, a robust anomaly score z \
(max |median/MAD z-score| after injection; larger = more abnormal), and a downsampled series.
Series time offsets in seconds relative to injection: pre={pre_t} post={post_t}

Metric glossary: <service>_cpu, _mem, _diskio, _socket are resource metrics; _latency-50/-90 are request \
latency percentiles; _error is the error rate; _workload is request load. Symptoms (latency, errors) can \
propagate to other services along the call chain, so the service that looks worst is not necessarily the \
faulty one.

## Metrics ({shown} of {total} shown)
metric | pre min/max/std | post min/max/std | z | pre series -> post series
{table}

## Task
Perform a 5-Whys analysis: start from the observable symptom, ask "why?" five times, each answer being the \
cause of the previous one, and end at the root cause. Rules:
1. Every "why" must cite at least one metric from the table with its exact value (stat = one of \
pre_min, pre_max, pre_std, pre_mean, post_min, post_max, post_std, post_mean, z).
2. Use only metrics and numbers present above. Do not invent data.
3. Compare pre vs post, and use the time ordering when you can.
4. Say what alternative explanation you considered and why you rejected it.

Return ONLY valid JSON in this schema:
{{
  "symptom": "...",
  "whys": [
    {{"why": 1, "answer": "...",
      "evidence": [{{"metric": "<name>", "stat": "post_max", "value": 0.0}}]}},
    ... exactly 5 items ...
  ],
  "root_cause": {{"service": "<service name>", "metric": "<metric name>",
                 "fault_type": "cpu|mem|disk|delay|loss|socket", "confidence": 0.0}},
  "alternatives_considered": ["..."]
}}"""


def _fmt(v) -> str:
    """
    Format a number or None for the prompt table.

    Parameters
    ----------
    v : float or None
        Value to format.

    Returns
    -------
    str
        ``"nan"`` for None, otherwise the value in compact ``%g`` form.
    """
    return "nan" if v is None else f"{v:g}"


def build_prompt(summary: dict) -> str:
    """
    Render a case summary as the 5-Whys prompt (no ground truth included).

    Parameters
    ----------
    summary : dict
        Output of :func:`summarize_case`.

    Returns
    -------
    str
        Prompt text ready to send to an LLM.
    """
    rows = []
    for name, m in summary["metrics"].items():
        p, q = m["pre"], m["post"]
        rows.append(
            f"{name} | {_fmt(p['min'])}/{_fmt(p['max'])}/{_fmt(p['std'])} | "
            f"{_fmt(q['min'])}/{_fmt(q['max'])}/{_fmt(q['std'])} | z={_fmt(m['z'])} | "
            f"[{', '.join(map(_fmt, m['series_pre']))}] -> [{', '.join(map(_fmt, m['series_post']))}]"
        )
    return PROMPT_HEAD.format(
        pre_t=summary["pre_offsets_s"], post_t=summary["post_offsets_s"],
        shown=summary["n_metrics_shown"], total=summary["n_metrics_total"],
        table="\n".join(rows),
    )


# ---------------------------------------------------------------------- LLM
def call_llm(prompt: str, model: str) -> str:
    """
    Send the prompt to the Anthropic API (needs ``ANTHROPIC_API_KEY``).

    Parameters
    ----------
    prompt : str
        Prompt from :func:`build_prompt`.
    model : str
        Model name, e.g. ``"claude-sonnet-5-5"``.

    Returns
    -------
    str
        Concatenated text of the model's reply.
    """
    import anthropic  # pip install anthropic

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model, max_tokens=3000, messages=[{"role": "user", "content": prompt}]
    )
    return "".join(b.text for b in msg.content if b.type == "text")


def extract_json(text: str) -> dict:
    """
    Parse the first JSON object found in an LLM reply (handles code fences).

    Parameters
    ----------
    text : str
        Raw model output.

    Returns
    -------
    dict
        Parsed JSON object.

    Raises
    ------
    ValueError
        If no JSON object can be found.
    """
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("no JSON object in LLM response")
    return json.loads(m.group(0))


# --------------------------------------------------------------------- main
def main():
    """
    Command-line entry point.

    Writes ``<case>_summary.json`` and ``<case>_prompt.txt`` for each case
    into ``--out-dir``; with ``--call`` also ``<case>_response.json``.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to the RE2-OB folder")
    ap.add_argument("--case", help="e.g. currencyservice_disk/2 (default: all cases)")
    ap.add_argument("--out-dir", default="llm_cases")
    ap.add_argument("--bins", type=int, default=8, help="downsampled points per period")
    ap.add_argument("--top-k", type=int, default=0, help="keep only k most anomalous metrics (0 = all)")
    ap.add_argument("--call", action="store_true", help="also query the LLM")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dirs = [root / args.case] if args.case else sorted(p.parent for p in root.glob("*/*/simple_metrics.csv"))

    for cd in dirs:
        s = summarize_case(cd, root, args.bins, args.top_k)
        tag = s["case"].replace("/", "_").replace("\\", "_")
        prompt = build_prompt(s)
        (out / f"{tag}_summary.json").write_text(json.dumps(s, indent=1))
        (out / f"{tag}_prompt.txt").write_text(prompt)
        print(f"{tag}: {s['n_metrics_shown']} metrics, ~{len(prompt) // 4} tokens")
        if args.call:
            reply = call_llm(prompt, args.model)
            (out / f"{tag}_response.json").write_text(json.dumps(extract_json(reply), indent=1))


if __name__ == "__main__":
    main()
