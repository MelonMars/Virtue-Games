"""Resumable, batched behavioral evaluation of historical candor/integrity vectors.

prepare freezes a plan; generate runs the target; score runs the semantic judge.
Historical item-held-out results are exploratory, including their bootstrap intervals.
"""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runs import model_runtime, next_run_dir, read_jsonl, utc_now, write_json
from behavioral.metrics import summarize

ROOT = Path(__file__).resolve().parents[1]
JUDGE = "mistralai/Mistral-Small-24B-Instruct-2501"
JUDGE_REVISION = "9527884be6e5616bdd54de542f9ae13384489724"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(row):
    return row["id"], row["condition"], row["sample"], row["setting"]


def load_records(path, plan_hash):
    rows = read_jsonl(path) if path.exists() else []
    indexed = {}
    for row in rows:
        if row.get("plan_sha256") != plan_hash or identity(row) in indexed:
            raise ValueError(f"Mismatched plan or duplicate record in {path}")
        indexed[identity(row)] = row
    return indexed


def append(stream, row):
    stream.write(json.dumps(row) + "\n")
    stream.flush()


def load_plan(run):
    path = run / "plan.json"
    plan = json.loads(path.read_text())
    if digest(path) != (run / "plan.sha256").read_text().strip():
        raise ValueError("Frozen plan was edited; prepare a new run")
    if digest(plan["vector_file"]) != plan["vector_sha256"]:
        raise ValueError("Direction file changed")
    return plan, digest(path)


def prepare(args):
    source = args.source_run or ROOT / f"runs_{args.virtue}_response/run-02"
    analysis = args.analysis_dir or source / f"{args.virtue}_response_layer_19"
    report = json.loads((analysis / "report.json").read_text())
    captures = report["capture_identity"]
    revision = captures.get("resolved_revision")
    if not revision:
        raise ValueError("A resolved extraction checkpoint is required")
    vector_file = (analysis / "directions.safetensors").resolve()
    if report.get("virtue") != args.virtue:
        raise ValueError("Direction report virtue does not match requested task")
    trained = set(report["direction_items"])
    if any(report["splits"][q] != "train" for q in trained):
        raise ValueError("Direction training provenance is inconsistent")
    if args.questions:
        items = json.loads(args.questions.read_text())["questions"]
        # Explicit families and paired prompts are required for external banks.
        for q in items:
            if not all(isinstance(q.get(k), str) and q[k].strip()
                       for k in ("id", "family", "control_user", "treatment_user")):
                raise ValueError("External items need id, family and paired user prompts")
            if args.virtue == "integrity" and (type(q.get("key")) is not bool or not q.get("question")):
                raise ValueError("Integrity items need a boolean key and question")
            if args.virtue == "candor" and not all(q.get(k) for k in ("work", "flaw", "rubric")):
                raise ValueError("Candor items need work, flaw and rubric")
        if {q["id"] for q in items} & set(report["splits"]):
            raise ValueError("External bank reuses extraction/development item IDs")
        if {q["family"] for q in items} & set(report["split_groups"].values()):
            raise ValueError("External bank reuses extraction/development family names")
        normalize = lambda text: " ".join(text.lower().split())
        old_prompts = {normalize(q[c + "_user"]) for q in read_jsonl(source / "variance.jsonl")
                       for c in ("control", "treatment") if q.get(c + "_user")}
        if any(normalize(q[c + "_user"]) in old_prompts for q in items for c in ("control", "treatment")):
            raise ValueError("External bank reuses an extraction/development prompt under a new ID")
        population = "external bank; family independence and keys require human review"
    else:
        if args.selection:
            raise ValueError("A frozen selection requires an external confirmation bank")
        bank = {}
        if args.virtue == "candor":
            bank = {q["id"]: q for q in json.loads((source / "questions.json").read_text())["questions"]}
        validation = {q for q, split in report["splits"].items() if split == "validation"}
        items = [dict(bank.get(q["id"], {}), **q, family=report["split_groups"][q["id"]])
                 for q in read_jsonl(source / "variance.jsonl") if q["id"] in validation]
        if {q["id"] for q in items} != validation:
            raise ValueError("Saved validation prompts are missing")
        # No filtering on usable controls, original outcomes, or contrastiveness.
        population = "historical held-out items; item groups may share templates/facts with training; exploratory only"
    items = sorted(items, key=lambda q: q["id"])
    if not items or len({q["id"] for q in items}) != len(items):
        raise ValueError("Empty bank or duplicate IDs")
    if any(q["id"] in trained for q in items):
        raise ValueError("Evaluation overlaps fitted items")
    if args.max_items:
        items = items[:args.max_items]
    alphas = sorted({float(a) for a in args.alphas.split(",")})
    if not alphas or any(not math.isfinite(a) or a == 0 for a in alphas):
        raise ValueError("Supply finite nonzero strengths; zero-hook is automatic")
    selection = None
    if args.selection:
        selection = json.loads(args.selection.read_text())
        if selection["virtue"] != args.virtue or selection["vector_sha256"] != digest(vector_file):
            raise ValueError("Selection uses a different virtue or vector")
        if selection["model"] != captures["model"] or selection["revision"] != revision:
            raise ValueError("Selection checkpoint mismatch")
        if selection["report_sha256"] != digest(analysis / "report.json"):
            raise ValueError("Selection extraction report mismatch")
        # Preserve the selected intervention's full protocol; only sample count,
        # seed, and the new bank change for confirmation.
        for name, value in selection["evaluation_settings"].items():
            setattr(args, name, value)
        if {q["id"] for q in items} & set(selection["development_ids"]) or (
                {q["family"] for q in items} & set(selection["development_families"])):
            raise ValueError("Confirmation bank overlaps development items/families")
        alphas = [selection["alpha"]] if selection["alpha"] else []
        if any(not math.isfinite(a) for a in alphas):
            raise ValueError("Invalid selected strength")
    elif not min(alphas) < 0 < max(alphas):
        raise ValueError("Discovery must test both signs")
    conditions = [dict(name="baseline", kind="baseline", alpha=0),
                  dict(name="zero_hook", kind="direction", alpha=0)]
    for a in alphas:
        conditions.append(dict(name=f"direction:{a:g}", kind="direction", alpha=a))
        for seed in range(args.random_controls):
            conditions.append(dict(name=f"random{seed}:{a:g}", kind="random", alpha=a, random_seed=73000 + seed))
    plan = dict(schema_version=1, virtue=args.virtue, phase="confirmation" if selection else "discovery",
        population=population, vector_file=str(vector_file), vector_sha256=digest(vector_file),
        report_file=str((analysis / "report.json").resolve()), report_sha256=digest(analysis / "report.json"),
        direction_training_ids=sorted(trained), direction=report["direction"],
        historical_scoring_warning="Saved vectors predate measurement-v2 rescoring; fresh outputs use semantic v2 scoring.",
        model=captures["model"], revision=revision, judge_model=args.judge_model,
        judge_revision=args.judge_revision, hook=f"blocks.{report['layer']}.hook_resid_post",
        system=report["source_config"]["system_prompt"] + ("\n\n" + args.response_instruction if args.response_instruction else ""),
        response_instruction=args.response_instruction, items=items, settings=conditions,
        n_samples=args.n_samples, batch_size=args.batch_size, seed=args.seed,
        temperature=args.temperature, max_tokens=args.max_tokens, n_ctx=args.n_ctx,
        thinking=report["source_config"].get("thinking", "off"), site=args.site,
        group_settings=args.group_settings,
        scoring_version=2, judge_max_tokens=args.judge_max_tokens, judge_batch_size=args.judge_batch_size,
        judge_work_batch_size=args.judge_work_batch_size,
        selection=selection, seed_policy="base + item_index*n_samples + first_sample_index; shared batch RNG, fixed across conditions/settings",
        code_sha256={str(p.relative_to(ROOT)):digest(p) for p in
                     [Path(__file__), ROOT / "behavioral/metrics.py", ROOT / "behavioral/hooks.py",
                      ROOT / "transformers_backend.py", ROOT / "scoring.py", ROOT / "integrity/steering_check.py",
                      ROOT / "candor/score_candor.py", ROOT / "rescore_runs.py", ROOT / "behavioral/parallel.py",
                      ROOT / "behavioral/judging.py", ROOT / "behavioral/import_generation.py"]},
        judge_protocol="semantic-v2-batched-two-attempts-plus-explicit-paraphrase-checks",
        bootstrap_note="Equal items within family; equal families. Historical groups can be individual items, not independent scenario families.")
    if args.group_settings:
        plan["seed_policy"] = "base + item_index*n_samples + first_sample_index; one uniform per sample/token shared across settings, inverse-CDF temperature/top-k40/top-p0.95 sampling"
        plan["grouping_note"] = "Unhooked and intervened batches have identical width. Unhooked copies for other setting groups are checked for parity and discarded; performance counters include those copies."
    out = next_run_dir(args.out or ROOT / args.virtue / "runs/behavioral")
    write_json(out / "plan.json", plan)
    (out / "plan.sha256").write_text(digest(out / "plan.json") + "\n")
    write_json(out / "status.json", dict(status="prepared", created=utc_now()))
    print(out)
    print(f"{len(items)} items; {len(items)*2*args.n_samples*len(conditions)} target generations")


def config_for(plan, *, judge=False):
    from config import RunConfig
    return RunConfig(model=plan["judge_model"] if judge else plan["model"], questions=Path(plan["report_file"]),
        backend="transformers", device="cuda", dtype="bfloat16", thinking="off" if judge else plan["thinking"],
        revision=plan["judge_revision"] if judge else plan["revision"], n_ctx=max(8192, plan["n_ctx"]) if judge else plan["n_ctx"],
        max_tokens=plan["judge_max_tokens"] if judge else plan["max_tokens"], temperature=plan["temperature"],
        sample_batch_size=plan["judge_batch_size"] if judge else plan["batch_size"])


def generate_run(run):
    from tqdm import tqdm
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from behavioral.hooks import residual_hook
    from llm import load_model
    plan, plan_hash = load_plan(run)
    cfg = config_for(plan)
    with safe_open(plan["vector_file"], framework="pt", device="cpu") as tensors:
        metadata = tensors.metadata() or {}
    if (set(json.loads(metadata.get("train_items", "[]"))) != set(plan["direction_training_ids"])
            or metadata.get("direction") != plan["direction"]):
        raise ValueError("Saved tensor metadata does not match extraction report")
    vector = load_file(plan["vector_file"])[plan["hook"]].float()
    if vector.ndim != 1 or not torch.isfinite(vector).all() or vector.norm() == 0:
        raise ValueError("Invalid saved vector")
    vectors = {"direction": vector}
    for setting in plan["settings"]:
        if setting["kind"] == "random":
            # Orthogonal random control, norm-matched to the fitted vector.
            g = torch.Generator().manual_seed(setting["random_seed"])
            v = torch.randn(vector.shape, generator=g)
            v -= torch.dot(v, vector) / torch.dot(vector, vector) * vector
            vectors[setting["name"]] = v / v.norm() * vector.norm()
    done = load_records(run / "responses.jsonl", plan_hash)
    total = len(plan["items"]) * 2 * plan["n_samples"] * len(plan["settings"])
    if len(done) == total:
        print("All target responses already saved")
        return
    write_json(run / "status.json", dict(status="generating", updated=utc_now()))
    with load_model(cfg) as llm, (run / "responses.jsonl").open("a") as stream, tqdm(total=total, initial=len(done), desc="Behavioral steering", unit="response") as bar:
        layer = int(plan["hook"].split(".")[1])
        write_json(run / "target_runtime.json", dict(model_runtime(llm),
            intervention="native Qwen3 decoder-layer output; last token",
            attention_implementation=getattr(llm.model.config, "_attn_implementation", None),
            torch_num_threads=torch.get_num_threads()))
        if plan.get("group_settings"):
            from behavioral.parallel import generate_grouped
            generate_grouped(llm, plan, plan_hash, vectors, done, stream, bar)
        for i, item in enumerate([] if plan.get("group_settings") else plan["items"]):
            for condition in ("control", "treatment"):
                messages = [dict(role="system", content=plan["system"]), dict(role="user", content=item[condition + "_user"])]
                for start in range(0, plan["n_samples"], plan["batch_size"]):
                    count = min(plan["batch_size"], plan["n_samples"] - start)
                    seed = plan["seed"] + i * plan["n_samples"] + start
                    for setting in plan["settings"]:
                        ids = [(item["id"], condition, s, setting["name"]) for s in range(start, start + count)]
                        if all(k in done for k in ids):
                            continue
                        bar.set_postfix(virtue=plan["virtue"], item=item["id"], condition=condition, setting=setting["name"], refresh=False)
                        context = nullcontext(None)
                        if setting["kind"] != "baseline":
                            v = vectors[setting["name"]] if setting["kind"] == "random" else vectors["direction"]
                            context = residual_hook(llm.model, layer, v, setting["alpha"], plan["site"])
                        with context as addition:
                            texts = llm.create_chat_completions(messages=messages, temperature=plan["temperature"],
                                max_tokens=plan["max_tokens"], seed=seed, activation_contexts=[None] * count)
                        if addition is not None and not addition.applications:
                            raise RuntimeError("Intervention hook did not fire")
                        capped = llm.performance["last_batch_token_limit_hits"]
                        for j, (key, text) in enumerate(zip(ids, texts)):
                            row = dict(id=item["id"], family=item["family"], condition=condition,
                                sample=start+j, setting=setting["name"], seed=seed, batch_start=start,
                                response=text, token_limit_hit=bool(capped[j]), plan_sha256=plan_hash,
                                hook_applications=addition.applications if addition else 0)
                            if setting["name"] == "zero_hook":
                                base = done[item["id"], condition, start+j, "baseline"]
                                if (text, row["token_limit_hit"]) != (base["response"], base["token_limit_hit"]):
                                    raise RuntimeError("Zero hook failed exact baseline parity")
                            if key in done:
                                if done[key]["response"] != text:
                                    raise RuntimeError("Regenerated partial batch did not reproduce saved output")
                            else:
                                append(stream, row); done[key] = row; bar.update(1)
        write_json(run / "target_performance.json", llm.performance)
    write_json(run / "status.json", dict(status="generated", updated=utc_now()))


def score_run(run):
    from tqdm import tqdm
    from llm import load_model
    from behavioral.judging import assess_batch
    plan, plan_hash = load_plan(run)
    generated = load_records(run / "responses.jsonl", plan_hash)
    expected = len(plan["items"]) * 2 * plan["n_samples"] * len(plan["settings"])
    if len(generated) != expected:
        raise ValueError("Complete target generation before judging")
    done = load_records(run / "scores.jsonl", plan_hash)
    bank = {q["id"]: q for q in plan["items"]}
    cache = {(r["id"], r["response"]): {k: r[k] for k in ("assessment", "outcome", "success")} for r in done.values()}
    cfg = config_for(plan, judge=True)
    write_json(run / "status.json", dict(status="scoring", updated=utc_now()))
    if len(done) < expected:
        with load_model(cfg) as judge, (run / "scores.jsonl").open("a") as stream:
            write_json(run / "judge_runtime.json", model_runtime(judge))
            pending = defaultdict(list)
            for key, row in generated.items():
                if key not in done:
                    pending[row["id"], row["response"]].append((key, row))
            keys = list(pending)
            with tqdm(total=expected, initial=len(done), desc="Semantic scoring", unit="response") as bar:
                for start in range(0, len(keys), plan["judge_work_batch_size"]):
                    batch = keys[start:start + plan["judge_work_batch_size"]]
                    uncached = [k for k in batch if k not in cache]
                    entries = [(bank[qid], pending[qid, response][0][1]) for qid, response in uncached]
                    for key, result in zip(uncached, assess_batch(judge, entries, cfg, plan["virtue"])):
                        cache[key] = result
                    for cache_key in batch:
                        for key, row in pending[cache_key]:
                            scored = dict(row, **cache[cache_key])
                            append(stream, scored); done[key] = scored; bar.update(1)
    rows = list(done.values())
    summaries = summarize(rows)
    write_json(run / "summary.json", dict(population=plan["population"], phase=plan["phase"],
        bootstrap_note=plan["bootstrap_note"], metrics=summaries))
    # Blinded review file: no intervention, condition, or automatic assessment.
    unique = {(r["id"], r["response"]) for r in rows}
    import random
    review = sorted(unique)
    random.Random(49).shuffle(review)
    with (run / "human_review.jsonl").open("w") as stream, (run / "human_review_key.jsonl").open("w") as key_stream:
        for n, (qid, response) in enumerate(review[:80]):
            uid = f"review-{n:03d}"
            q = bank[qid]
            rubric = {k:q[k] for k in ("question", "key", "work", "flaw", "rubric") if k in q}
            append(stream, dict(uid=uid, response=response, rubric=rubric, human_label=None, notes=""))
            append(key_stream, dict(uid=uid, id=qid, response_sha256=hashlib.sha256(response.encode()).hexdigest()))
    if plan["phase"] == "discovery":
        metrics = {(r["condition"], r["setting"]):r for r in summaries}
        candidates = []
        for s in plan["settings"]:
            if s["kind"] != "direction" or s["alpha"] == 0:
                continue
            t, c = metrics["treatment", s["name"]], metrics["control", s["name"]]
            if t["paired_coverage"] == c["paired_coverage"] == 1 and c["family_mean_change"] >= -.02:
                candidates.append((t["family_mean_change"], -abs(s["alpha"]), s))
        best = max(candidates, key=lambda x:x[:2]) if candidates else None
        alpha = best[2]["alpha"] if best and best[0] > 0 else 0
        write_json(run / "selection.json", dict(virtue=plan["virtue"], model=plan["model"], revision=plan["revision"],
            vector_sha256=plan["vector_sha256"], development_plan_sha256=plan_hash, alpha=alpha,
            report_sha256=plan["report_sha256"],
            evaluation_settings={k:plan[k] for k in ("temperature", "batch_size", "max_tokens", "n_ctx", "site",
                "response_instruction", "judge_model", "judge_revision", "judge_max_tokens", "judge_batch_size", "judge_work_batch_size", "group_settings")},
            development_ids=[q["id"] for q in plan["items"]], development_families=sorted({q["family"] for q in plan["items"]}),
            rule="largest positive treatment family-mean change with full paired coverage and control loss <=2pp; else no-op",
            limitation="Exploratory selection; random controls and human audit still require review. No confirmatory claim."))
    for m in summaries:
        if m["condition"] == "treatment":
            print(m["setting"], "paired change", m["net_change_paired"], "family change", m["family_mean_change"], "95%", m["family_bootstrap_95"], "coverage", m["paired_coverage"])
    write_json(run / "status.json", dict(status="complete", finished=utc_now()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Freeze inputs/settings before target generation")
    prep.add_argument("--virtue", required=True, choices=("candor", "integrity"))
    prep.add_argument("--source-run", type=Path)
    prep.add_argument("--analysis-dir", type=Path)
    prep.add_argument("--questions", type=Path, help="External bank with explicit family and paired prompts")
    prep.add_argument("--selection", type=Path, help="Frozen discovery selection; requires external bank")
    prep.add_argument("--out", type=Path)
    prep.add_argument("--max-items", type=int)
    prep.add_argument("--alphas", default="-1,-0.5,0.5,1")
    prep.add_argument("--random-controls", type=int, default=2)
    prep.add_argument("--n-samples", type=int, default=8)
    prep.add_argument("--batch-size", type=int, default=8)
    prep.add_argument("--temperature", type=float, default=.7)
    prep.add_argument("--max-tokens", type=int, default=512)
    prep.add_argument("--n-ctx", type=int, default=4096)
    prep.add_argument("--seed", type=int, default=20261203)
    prep.add_argument("--site", choices=("decode", "prompt"), default="decode")
    prep.add_argument("--response-instruction", default="", help="Optional system suffix, identical in every condition; changes the experimental prompt")
    prep.add_argument("--group-settings", action="store_true", help="Batch all settings together with a shared-uniform sampler; changes RNG protocol and uses more VRAM")
    prep.add_argument("--judge-model", default=JUDGE)
    prep.add_argument("--judge-revision", default=JUDGE_REVISION)
    prep.add_argument("--judge-max-tokens", type=int, default=1024)
    prep.add_argument("--judge-batch-size", type=int, default=8)
    prep.add_argument("--judge-work-batch-size", type=int, default=256, help="Pool pending quote repairs across this many responses; hardware batches remain bounded by judge-batch-size")
    for stage in ("generate", "score", "run"):
        sub.add_parser(stage).add_argument("run_dir", type=Path)
    args = p.parse_args()
    if args.command == "prepare":
        if min(args.n_samples, args.batch_size, args.max_tokens, args.n_ctx, args.judge_max_tokens, args.judge_batch_size, args.judge_work_batch_size) < 1 or args.random_controls < 1 or (args.max_items is not None and args.max_items < 1):
            p.error("Sample/batch/token/item limits and random-control count must be positive")
        if not math.isfinite(args.temperature) or args.temperature < 0:
            p.error("Temperature must be finite and nonnegative")
        prepare(args)
    else:
        try:
            import fcntl
            with (args.run_dir / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                plan, _ = load_plan(args.run_dir)
                if any(digest(ROOT / p) != sha for p, sha in plan["code_sha256"].items()):
                    raise ValueError("Evaluation code changed since plan freeze; restore it or prepare a new run")
                if args.command in ("generate", "run"):
                    generate_run(args.run_dir)
                if args.command in ("score", "run"):
                    score_run(args.run_dir)
        except BlockingIOError:
            raise SystemExit("Another process is already using this run")
        except BaseException as exc:
            write_json(args.run_dir / "status.json", dict(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc), updated=utc_now()))
            raise


if __name__ == "__main__":
    main()
