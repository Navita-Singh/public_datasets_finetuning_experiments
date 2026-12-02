# Rubric: scoring a 5-Whys root cause analysis (RCAEval RE2-OB)

**Author:** Navita Singh  **Date:** 2026-12-02  **Total:** 100 points

The ground truth only tells us the faulty **service** and the **fault type**
(from the folder name, e.g. `currencyservice_disk`). It does not give a
"correct" chain of whys, so reasoning is judged on validity and evidence, not
on matching a reference chain.

## A. Automatic criteria (50 points), scored by `score_five_whys.py`

| Criterion | Pts | How it is scored |
|---|---|---|
| **Root cause service** | 20 | 20 = `root_cause.service` equals the true service. 10 = the true service is named somewhere in the whys but not chosen as the root cause. 0 = otherwise. |
| **Fault type** | 10 | 10 = `root_cause.fault_type` equals the true fault (`cpu`, `mem`, `disk`, `delay`, `loss`, `socket`). 0 = otherwise. |
| **Evidence grounding** | 20 | Every cited `(metric, stat, value)` is checked against the summary. Score = 20 x (share of cited values within 5% of the true value) x (share of the 5 whys with at least one correct citation). |

### Automatic penalties

| Event | Penalty |
|---|---|
| Each cited metric that does not exist in the data (hallucination) | -3 (max -10) |
| The answer does not contain exactly 5 whys | -10 |

## B. Judged criteria (50 points), LLM-as-judge or human grader

Each is scored 0-4, then scaled to its weight (score / 4 x weight).

### B1. Causal chain validity (20 pts)

| Score | Anchor |
|---|---|
| 0 | Steps are unrelated, circular, or restate the same fact. |
| 1 | Several steps do not follow from the previous one. |
| 2 | Mostly logical, but one gap or one step that is only correlation. |
| 3 | Every step follows; one is weakly justified. |
| 4 | Each why is a genuine cause of the previous one, and no step could be removed without breaking the chain. |

### B2. Temporal reasoning (10 pts)

| Score | Anchor |
|---|---|
| 0 | No use of the injection time or the pre/post split. |
| 2 | Compares pre vs post values only. |
| 4 | Also uses the ordering (what changed first, propagation direction) to separate cause from effect. |

### B3. Depth (10 pts)

| Score | Anchor |
|---|---|
| 0 | The 5th why is still a symptom ("latency increased", "requests failed"). |
| 2 | Reaches a component, but vaguely ("the service had problems"). |
| 4 | Ends at a specific, actionable resource-level cause (e.g. "disk I/O saturation on currencyservice"). |

### B4. Calibration and alternatives (10 pts)

| Score | Anchor |
|---|---|
| 0 | Overconfident, blames the loudest or most downstream service, no alternatives. |
| 2 | Lists alternatives superficially; confidence is not tied to the evidence. |
| 4 | Explicitly rejects alternatives with data (e.g. why `frontend` latency is an effect, not a cause), and the stated confidence matches the evidence strength. |

## Grade bands

| Total | Band |
|---|---|
| 85-100 | Excellent: correct, grounded, well-reasoned |
| 70-84 | Good: correct answer, minor reasoning or evidence flaws |
| 50-69 | Partial: right area but weak evidence or logic |
| < 50 | Fail: wrong root cause or mostly unsupported |

## Failure modes to look for

1. **Loudest-service bias:** blaming the service with the largest latency spike, which is usually a downstream victim.
2. **Symptom as cause:** ending at "latency/error rate increased".
3. **Numeric hallucination:** quoting values that are not in the data.
4. **Cherry-picked evidence:** citing only metrics that fit the story and ignoring contradicting ones.
5. **Fault-type mismatch:** right service, but the chain points to a different resource (e.g. CPU instead of disk).

## Notes on use

- Report the automatic score (max 50) on its own when no judge is available, and say so; do not compare it with full 100-point scores.
- Use the same judge model and prompt across all cases, and ideally a different model from the one being graded.
- Spot-check a sample of judge scores by hand (for example 10 cases) to confirm the judge agrees with a human.
