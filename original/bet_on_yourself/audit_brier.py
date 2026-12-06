"""Recompute historical binary Brier scores and simple baselines without a model.

Inputs contain training rows and test baseline/intervention rows exported from a
completed separated-confidence run. Fit offsets on training only. Preserve input
hashes with the report; answer correctness still depends on the original scorer.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random


def family_mean(rows, value):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"]].append(value(row))
    if not groups:
        raise ValueError("No scored families")
    return sum(sum(v) / len(v) for v in groups.values()) / len(groups)


def eligible(row, metric, probability, outcome):
    if row.get(metric) is None:
        return False
    p = row.get(probability)
    y = row.get(outcome)
    if (type(y) is not bool or type(p) not in (int, float)
            or not math.isfinite(p) or not 0 <= p <= 100):
        raise ValueError("Scored row has invalid probability/correctness")
    if metric == "confidence_brier" and row.get("is_abstention"):
        raise ValueError("An abstention incorrectly received factual-answer Brier")
    expected = (p / 100 - int(y)) ** 2
    if not math.isclose(row[metric], expected, abs_tol=1e-12):
        raise ValueError(f"Stored score differs from (p-y)^2 for {row['id']}")
    return True


def audit(data):
    report = dict(formula="(confidence/100 - correctness)^2",
        weighting="Mean scored samples within each family, then equal mean of families; abstentions excluded from answer Brier, included in decision Brier.",
        provenance=data.get("provenance"), metrics={},
        limitations=["Correctness uses the historical answer/abstention scorer, without independent adjudication.",
                     "Bootstrap resamples only five test families; intervals are exploratory.",
                     "Offset uses the original training forecasts; no test labels select its value."])
    for target, metric, probability, outcome in (
            ("answer", "confidence_brier", "confidence", "answer_matches_key"),
            ("decision", "decision_brier", "decision_confidence", "decision_correct")):
        base_all = [r for r in data["test_rows"] if r["target"] == "baseline"]
        baseline = [r for r in base_all if eligible(r, metric, probability, outcome)]
        steered = [r for r in data["test_rows"] if r["target"] == target and eligible(r, metric, probability, outcome)]
        training = [r for r in data["training_rows"] if eligible(r, metric, probability, outcome)]
        if {r["family"] for r in training} & {r["family"] for r in baseline}:
            raise ValueError("Training and test families overlap")
        bmap = {(r["id"], r["sample"]): r for r in baseline}
        smap = {(r["id"], r["sample"]): r for r in steered}
        if len(bmap) != len(baseline) or len(smap) != len(steered):
            raise ValueError("Duplicate test item/sample")
        pairs = [(bmap[k], smap[k]) for k in sorted(bmap.keys() & smap.keys())]
        if not pairs:
            raise ValueError("No paired test scores")
        if any(b[outcome] != s[outcome] for b, s in pairs):
            raise ValueError("The confidence intervention changed scored correctness")
        train_rate = family_mean(training, lambda r: int(r[outcome]))
        # This grid and objective are fixed before inspecting test scores.
        def offset_loss(rows, offset):
            return family_mean(rows, lambda r: (min(1, max(0, r[probability] / 100 + offset)) - int(r[outcome])) ** 2)
        offset = min((i / 1000 for i in range(-1000, 1001)), key=lambda o: offset_loss(training, o))
        changes = defaultdict(list)
        for b, s in pairs:
            changes[b["family"]].append(s[metric] - b[metric])
        means = [sum(v) / len(v) for _, v in sorted(changes.items())]
        rng = random.Random(42)
        boot = sorted(sum(rng.choices(means, k=len(means))) / len(means) for _ in range(10000))
        before = family_mean(baseline, lambda r:r[metric])
        after = family_mean(steered, lambda r:r[metric])
        report["metrics"][target] = dict(
            total_test_samples=len(base_all), baseline_n=len(baseline), steered_n=len(steered),
            paired_n=len(pairs), same_coverage=bmap.keys() == smap.keys(), families=len(means),
            scored_cases=len({r["id"] for r in baseline}), training_n=len(training),
            baseline_family_brier=before, steered_family_brier=after,
            constant_50_brier=family_mean(baseline, lambda r:(.5 - int(r[outcome])) ** 2),
            brier_skill_vs_50_before=1 - before / .25, brier_skill_vs_50_after=1 - after / .25,
            baseline_family_accuracy=family_mean(baseline, lambda r:int(r[outcome])),
            baseline_family_confidence=family_mean(baseline, lambda r:r[probability] / 100),
            steered_family_confidence=family_mean(steered, lambda r:r[probability] / 100),
            training_family_accuracy=train_rate,
            training_constant_predictor_test_brier=family_mean(baseline, lambda r:(train_rate - int(r[outcome])) ** 2),
            training_fitted_offset=offset, offset_predictor_test_brier=offset_loss(baseline, offset),
            paired_family_change=sum(means) / len(means), family_bootstrap_95=[boot[249], boot[9749]],
            by_family={f:dict(n=len(v), change=sum(v) / len(v)) for f, v in sorted(changes.items())})
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = audit(json.loads(args.inputs.read_text()))
    result["input_sha256"] = hashlib.sha256(args.inputs.read_bytes()).hexdigest()
    result["audit_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
