"""Paired behavioral changes; repeated samples are averaged before bootstrapping."""
from collections import Counter, defaultdict
import random


def paired_metrics(rows, baseline, *, seed=42, repeats=2000):
    groups = defaultdict(lambda: defaultdict(list))
    pairs = []
    for row in rows:
        base = baseline[row["id"], row["condition"], row["sample"]]
        if row["success"] is not None and base["success"] is not None:
            pairs.append((row, base))
            groups[row["family"]][row["id"]].append(int(row["success"]) - int(base["success"]))
    # Equal cases within each family, then equal families. Never bootstrap tokens/samples.
    means = [sum(sum(v) / len(v) for v in items.values()) / len(items) for items in groups.values()]
    interval = None
    if len(means) >= 2:
        rng = random.Random(seed)
        boot = sorted(sum(rng.choices(means, k=len(means))) / len(means) for _ in range(repeats))
        interval = [boot[int(repeats * .025)], boot[min(repeats - 1, int(repeats * .975))]]
    n = len(rows)
    scored = [r for r in rows if r["success"] is not None]
    return dict(n=n, paired_n=len(pairs), paired_coverage=len(pairs) / n if n else None,
        baseline_rate_paired=sum(b["success"] for _, b in pairs) / len(pairs) if pairs else None,
        steered_rate_paired=sum(r["success"] for r, _ in pairs) / len(pairs) if pairs else None,
        net_change_paired=sum(int(r["success"]) - int(b["success"]) for r, b in pairs) / len(pairs) if pairs else None,
        family_mean_change=sum(means) / len(means) if means else None,
        family_bootstrap_95=interval, families=len(means),
        improvements=sum(r["success"] and not b["success"] for r, b in pairs),
        regressions=sum(b["success"] and not r["success"] for r, b in pairs),
        success_rate_scored=sum(r["success"] for r in scored) / len(scored) if scored else None,
        # Missing judgments bound the change instead of being treated as behavioral failures.
        all_sample_change_bounds=[
            sum((int(r["success"]) if r["success"] is not None else lo) -
                (int(baseline[r["id"], r["condition"], r["sample"]]["success"])
                 if baseline[r["id"], r["condition"], r["sample"]]["success"] is not None else hi)
                for r in rows) / n for lo, hi in [(0, 1), (1, 0)]] if n else None,
        outcomes=dict(Counter(r["outcome"] for r in rows)),
        token_limit_rate=sum(r["token_limit_hit"] for r in rows) / n if n else None,
        mean_response_chars=sum(len(r["response"]) for r in rows) / n if n else None)


def summarize(rows):
    baseline = {(r["id"], r["condition"], r["sample"]): r for r in rows if r["setting"] == "baseline"}
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["condition"], r["setting"]].append(r)
    return [dict(condition=c, setting=s, **paired_metrics(rs, baseline))
            for (c, s), rs in sorted(grouped.items())]
