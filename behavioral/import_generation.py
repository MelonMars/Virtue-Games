"""Import complete, unchanged target responses into a new scoring-version run."""
import argparse
import hashlib
from pathlib import Path
import shutil

from behavioral.steering import append, digest, load_plan, load_records
from runs import utc_now, write_json


def import_generation(source, destination):
    old, old_hash = load_plan(source)
    new, _ = load_plan(destination)
    if (destination / "responses.jsonl").exists() or (destination / "scores.jsonl").exists():
        raise ValueError("Import into a new prepared run only")
    fields = ("virtue", "model", "revision", "vector_sha256", "hook", "system", "items", "settings",
              "n_samples", "batch_size", "seed", "temperature", "max_tokens", "n_ctx", "thinking", "site", "group_settings")
    if any(old[k] != new[k] for k in fields):
        raise ValueError("Target generation inputs/settings differ; cannot reuse observations")
    rows = load_records(source / "responses.jsonl", old_hash)
    expected = {(q["id"], c, s, setting["name"]) for q in new["items"]
                for c in ("control", "treatment") for s in range(new["n_samples"]) for setting in new["settings"]}
    if set(rows) != expected:
        raise ValueError("Source generation is incomplete or has unexpected records")
    new["imported_generation"] = dict(source_run=str(source.resolve()), source_plan_sha256=old_hash,
        source_responses_sha256=digest(source / "responses.jsonl"), source_code_sha256=old["code_sha256"],
        import_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note="Target observations unchanged; adjudication starts from scratch under the destination judge protocol.")
    write_json(destination / "plan.json", new)
    new_hash = digest(destination / "plan.json")
    (destination / "plan.sha256").write_text(new_hash + "\n")
    temporary = destination / "responses.jsonl.tmp"
    with temporary.open("w") as stream:
        for row in rows.values():
            append(stream, dict(row, plan_sha256=new_hash, generation_plan_sha256=old_hash))
    temporary.replace(destination / "responses.jsonl")
    for name in ("target_runtime.json", "target_performance.json"):
        if (source / name).exists():
            shutil.copyfile(source / name, destination / name)
    write_json(destination / "status.json", dict(status="generated", imported=utc_now()))
    print(f"Imported {len(rows)} unchanged target responses into {destination}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    import_generation(args.source, args.destination)


if __name__ == "__main__":
    main()
