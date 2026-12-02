#!/usr/bin/env python3
"""
Score an LLM's 5-Whys answer against the rubric in ``five_whys_rubric.md``.

Half of the rubric (50 points) is scored automatically from the summary JSON
and the ground truth; the other half (50 points) needs judgement (causal
chain, temporal reasoning, depth, calibration). For those, the script writes
a ready-to-use judge prompt (LLM-as-judge or a human grader) and merges the
judge's 0-4 scores when you pass them back.

Author
------
Navita Singh

Date
----
2026-12-02

Examples
--------
>>> python score_five_whys.py --summary llm_cases/currencyservice_disk_2_summary.json \\
...                           --response llm_cases/currencyservice_disk_2_response.json
>>> python score_five_whys.py --summary S.json --response R.json --judge-scores judge.json
"""
import argparse
import json
from pathlib import Path

from rca_llm_summary import build_prompt

WEIGHTS = {
    "root_cause_service": 20, "fault_type": 10, "evidence_grounding": 20,   # automatic
    "chain_validity": 20, "temporal_reasoning": 10, "depth": 10, "calibration": 10,  # judge
}
AUTO = ("root_cause_service", "fault_type", "evidence_grounding")
JUDGE = ("chain_validity", "temporal_reasoning", "depth", "calibration")
REL_TOL = 0.05          # numeric tolerance when checking cited values
HALLUCINATION_PENALTY = 3   # per cited metric that does not exist (max 10)
BAD_COUNT_PENALTY = 10      # response does not contain exactly 5 whys


# -------------------------------------------------------------- auto checks
def lookup(summary: dict, metric: str, stat: str):
    """
    Look up a cited statistic in the summary.

    Parameters
    ----------
    summary : dict
        Output of ``rca_llm_summary.summarize_case``.
    metric : str
        Metric name cited by the LLM.
    stat : str
        ``z`` or ``<phase>_<stat>`` such as ``post_max`` / ``pre_std``.

    Returns
    -------
    float or None
        The true value, or None if the metric or statistic does not exist.
    """
    m = summary["metrics"].get(metric)
    if m is None:
        return None
    if stat == "z":
        return m["z"]
    phase, _, s = stat.partition("_")
    return m.get(phase, {}).get(s) if phase in ("pre", "post") else None


def check_grounding(summary: dict, whys: list) -> dict:
    """
    Verify every cited (metric, stat, value) triple against the data.

    Parameters
    ----------
    summary : dict
        Case summary used to build the prompt.
    whys : list of dict
        The ``whys`` list of the LLM response.

    Returns
    -------
    dict
        ``score`` (0-1), ``n_items``, ``n_valid``, ``hallucinated`` (metrics
        that do not exist) and ``bad_values`` (cited numbers that do not
        match within ``REL_TOL``).
    """
    n_items = n_valid = 0
    halluc, bad, whys_ok = [], [], 0
    for w in whys:
        ok_here = False
        for ev in w.get("evidence", []) or []:
            n_items += 1
            true = lookup(summary, ev.get("metric", ""), ev.get("stat", ""))
            if true is None and ev.get("metric") not in summary["metrics"]:
                halluc.append(ev.get("metric"))
                continue
            try:
                val = float(ev.get("value"))
            except (TypeError, ValueError):
                bad.append(ev)
                continue
            if true is not None and abs(val - true) <= max(REL_TOL * abs(true), 1e-6):
                n_valid += 1
                ok_here = True
            else:
                bad.append(ev)
        whys_ok += ok_here
    frac_items = n_valid / n_items if n_items else 0.0
    frac_whys = whys_ok / 5
    return {"score": frac_items * min(frac_whys, 1.0), "n_items": n_items, "n_valid": n_valid,
            "whys_with_valid_evidence": whys_ok, "hallucinated": halluc, "bad_values": bad}


def auto_scores(summary: dict, resp: dict) -> dict:
    """
    Compute the three automatic criteria and penalties.

    Parameters
    ----------
    summary : dict
        Case summary (contains the ground truth).
    resp : dict
        Parsed LLM response.

    Returns
    -------
    dict
        Points for ``root_cause_service``, ``fault_type`` and
        ``evidence_grounding``, plus ``penalty`` and ``details``.
    """
    gt = summary["ground_truth"]
    rc = resp.get("root_cause", {}) or {}
    whys = resp.get("whys", []) or []

    pred_service = str(rc.get("service", "")).strip().lower()
    if pred_service == gt["service"]:
        svc = WEIGHTS["root_cause_service"]
    elif gt["service"] in json.dumps(whys).lower():
        svc = WEIGHTS["root_cause_service"] / 2       # named in the chain, not chosen
    else:
        svc = 0

    fault = WEIGHTS["fault_type"] if str(rc.get("fault_type", "")).strip().lower() == gt["fault"] else 0

    g = check_grounding(summary, whys)
    penalty = min(10, HALLUCINATION_PENALTY * len(g["hallucinated"]))
    if len(whys) != 5:
        penalty += BAD_COUNT_PENALTY
    return {
        "root_cause_service": svc, "fault_type": fault,
        "evidence_grounding": WEIGHTS["evidence_grounding"] * g["score"],
        "penalty": penalty,
        "details": {"predicted": rc, "ground_truth": gt, "n_whys": len(whys), "grounding": g},
    }


# ------------------------------------------------------------- judge prompt
JUDGE_PROMPT = """You are grading a 5-Whys root cause analysis of a microservice incident. Score each \
criterion from 0 to 4 using the anchors. Judge reasoning quality only; correctness of the final service/fault \
and numeric accuracy are scored elsewhere.

Known ground truth (for context): faulty service = {service}, fault = {fault}.

Criteria
- chain_validity: each "why" is a genuine cause of the previous one (not a restatement, not a leap). \
0 = unrelated/circular, 2 = mostly logical with one gap, 4 = every step follows and is necessary.
- temporal_reasoning: uses pre vs post change and the time ordering (what moved first, propagation direction). \
0 = none, 2 = pre/post only, 4 = pre/post and ordering/propagation used to separate cause from effect.
- depth: the 5th why ends at a resource- or component-level cause, not at a symptom such as "latency increased". \
0 = stops at symptom, 2 = reaches a component but vague, 4 = specific, actionable root cause.
- calibration: distinguishes symptom services from the root cause, considers and rejects alternatives, \
confidence matches the strength of evidence. 0 = overconfident / blames the loudest service, \
2 = lists alternatives superficially, 4 = well-argued alternatives and honest uncertainty.

Data shown to the analyst:
{prompt}

Analyst answer:
{answer}

Return ONLY JSON: {{"chain_validity": 0-4, "temporal_reasoning": 0-4, "depth": 0-4, \
"calibration": 0-4, "comments": "one or two sentences"}}"""


def build_judge_prompt(summary: dict, resp: dict) -> str:
    """
    Build the LLM-as-judge (or human grader) prompt for the judged criteria.

    Parameters
    ----------
    summary : dict
        Case summary.
    resp : dict
        Parsed LLM response to be graded.

    Returns
    -------
    str
        Judge prompt text.
    """
    gt = summary["ground_truth"]
    return JUDGE_PROMPT.format(
        service=gt["service"], fault=gt["fault"],
        prompt=build_prompt(summary), answer=json.dumps(resp, indent=1),
    )


# --------------------------------------------------------------------- main
def band(total: float) -> str:
    """
    Map a 0-100 total to a verbal band.

    Parameters
    ----------
    total : float
        Total score.

    Returns
    -------
    str
        ``excellent`` (>=85), ``good`` (>=70), ``partial`` (>=50) or ``fail``.
    """
    return "excellent" if total >= 85 else "good" if total >= 70 else "partial" if total >= 50 else "fail"


def main():
    """
    Command-line entry point.

    Prints the score breakdown. Without ``--judge-scores`` only the automatic
    50 points are reported and a judge prompt is written to
    ``--judge-prompt-out``.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--judge-scores", help="JSON with chain_validity, temporal_reasoning, depth, calibration (0-4)")
    ap.add_argument("--judge-prompt-out", default="judge_prompt.txt")
    args = ap.parse_args()

    summary = json.loads(Path(args.summary).read_text())
    resp = json.loads(Path(args.response).read_text())
    a = auto_scores(summary, resp)

    pts = {k: a[k] for k in AUTO}
    if args.judge_scores:
        j = json.loads(Path(args.judge_scores).read_text())
        pts.update({k: WEIGHTS[k] * min(max(float(j[k]), 0), 4) / 4 for k in JUDGE})
    else:
        Path(args.judge_prompt_out).write_text(build_judge_prompt(summary, resp))

    print(f"Case: {summary['case']}")
    for k, v in pts.items():
        print(f"  {k:<20} {v:5.1f} / {WEIGHTS[k]}")
    for k in JUDGE:
        if k not in pts:
            print(f"  {k:<20}   -   / {WEIGHTS[k]}  (pending judge)")
    print(f"  penalty              -{a['penalty']}")
    max_pts = sum(WEIGHTS[k] for k in pts)
    total = max(0.0, sum(pts.values()) - a["penalty"])
    print(f"\nScore: {total:.1f} / {max_pts}", end="")
    print(f"  -> {band(total)}" if args.judge_scores else f"  (automatic part only; judge prompt -> {args.judge_prompt_out})")
    d = a["details"]
    print(f"\nPredicted {d['predicted'].get('service')}/{d['predicted'].get('fault_type')} "
          f"vs truth {d['ground_truth']['service']}/{d['ground_truth']['fault']}; "
          f"{d['n_whys']} whys; {d['grounding']['n_valid']}/{d['grounding']['n_items']} cited values correct; "
          f"hallucinated metrics: {d['grounding']['hallucinated'] or 'none'}")


if __name__ == "__main__":
    main()
