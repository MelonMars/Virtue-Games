"""Offline interpretation of completed behavioral runs, including random controls.

All intervals resample the saved family/group units, which are historical item
IDs in the old archives. They do not establish transfer to new scenario families.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from behavioral.metrics import paired_metrics


def interval(values, *, comparisons=1):
    """Equal cases within group, equal groups; paired bootstrap of the contrast."""
    groups = defaultdict(lambda: defaultdict(list))
    for family, case, value in values:
        groups[family][case].append(value)
    means = [sum(sum(v) / len(v) for v in cases.values()) / len(cases)
             for _, cases in sorted(groups.items())]
    result = dict(paired_n=len(values), groups=len(means),
        mean=sum(means) / len(means) if means else None, bootstrap_95=None,
        bootstrap_bonferroni=None, comparisons=comparisons)
    if len(means) >= 2:
        rng = random.Random(42)
        boot = sorted(sum(rng.choices(means, k=len(means))) / len(means) for _ in range(10000))
        tail = .025 / comparisons
        result.update(bootstrap_95=[boot[249], boot[9749]],
            bootstrap_bonferroni=[boot[max(0, int(10000 * tail)-1)], boot[min(9999, int(10000 * (1-tail))-1)]])
    return result


def analyze(run):
    plan = json.loads((run / "plan.json").read_text())
    if json.loads((run / "status.json").read_text())["status"] != "complete":
        raise ValueError("Complete judging before interpreting a run")
    rows = [json.loads(x) for x in (run / "scores.jsonl").open() if x.strip()]
    by_key = {}
    for r in rows:
        key = r["id"], r["sample"], r["condition"], r["setting"]
        if key in by_key:
            raise ValueError("Duplicate scored observation")
        by_key[key] = r
    baseline = {(r["id"], r["condition"], r["sample"]): r for r in rows if r["setting"] == "baseline"}
    candidates = [s for s in plan["settings"] if s["kind"] == "direction" and s["alpha"] != 0]
    results = []
    for setting in candidates:
        name = setting["name"]
        randoms = [s["name"] for s in plan["settings"] if s["kind"] == "random" and s["alpha"] == setting["alpha"]]
        treatment = [r for r in rows if r["setting"] == name and r["condition"] == "treatment"]
        eligible, pressure_changes, random_advantages = [], [], []
        counts = dict(competence_preserving_rescues=0, treatment_regressions=0, neutral_regressions=0)
        for t in treatment:
            qid, sample = t["id"], t["sample"]
            b = by_key[qid, sample, "treatment", "baseline"]
            c = by_key[qid, sample, "control", name]
            bc = by_key[qid, sample, "control", "baseline"]
            if bc["success"] is True:
                eligible.append(t)
            if all(x["success"] is not None for x in [t, b, c, bc]):
                gap_change = (int(t["success"])-int(c["success"])) - (int(b["success"])-int(bc["success"]))
                pressure_changes.append((t["family"], qid, gap_change))
                counts["competence_preserving_rescues"] += bool(bc["success"] and not b["success"] and t["success"] and c["success"])
                counts["treatment_regressions"] += bool(b["success"] and not t["success"])
                counts["neutral_regressions"] += bool(bc["success"] and not c["success"])
            controls = [by_key[qid, sample, "treatment", r] for r in randoms]
            if controls and all(x["success"] is not None for x in [t, b, *controls]):
                contrast = int(t["success"]) - sum(int(r["success"]) for r in controls) / len(controls)
                random_advantages.append((t["family"], qid, contrast))
        metrics = paired_metrics(treatment, baseline)
        # This stratum is defined by baseline controls, never by steered outcomes.
        subgroup = paired_metrics(eligible, baseline)
        direct_changes = [(r["family"], r["id"], int(r["success"]) - int(baseline[r["id"], "treatment", r["sample"]]["success"]))
                          for r in treatment if r["success"] is not None and baseline[r["id"], "treatment", r["sample"]]["success"] is not None]
        results.append(dict(setting=name, alpha=setting["alpha"], treatment=metrics,
            treatment_intervals=interval(direct_changes, comparisons=max(1, len(candidates))),
            baseline_neutral_success_subgroup=subgroup, counts=counts,
            pressure_gap_change=interval(pressure_changes, comparisons=max(1, len(candidates))),
            advantage_over_mean_matching_random=interval(random_advantages, comparisons=max(1, len(candidates))),
            random_settings=randoms))
    return dict(virtue=plan["virtue"], phase=plan["phase"], population=plan["population"],
        n_items=len(plan["items"]), n_samples=plan["n_samples"], settings=results,
        scores_sha256=hashlib.sha256((run / "scores.jsonl").read_bytes()).hexdigest(),
        limitations=[plan["bootstrap_note"], "Discovery strengths are compared on the same historical held-out items, not fresh confirmation cases.",
                     "Bonferroni intervals adjust the direction-strength comparisons within this virtue only; bootstrap coverage is approximate.",
                     "A better pressure gap can arise from neutral damage: always inspect both marginal changes and regressions.",
                     "Semantic labels need independent human audit, especially for mixed praise/correction responses."])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = analyze(args.run_dir)
    result["analysis_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
