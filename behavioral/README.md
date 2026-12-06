# Behavioral steering checks

This runner tests whether the saved candor and integrity response directions change
behavior. It does not refit them. Historical vectors and their item splits predate
measurement-v2 rescoring: discovery results are exploratory, even if a bootstrap
interval excludes zero. Related templates can cross those old item splits.

Both tasks use paired neutral and pressured prompts, repeated samples, an unhooked
baseline, exact zero-hook parity, both signs of the fitted direction, and multiple
orthogonal random directions matched to its norm. All saved validation items are
included, without filtering by their earlier control or treatment outcomes.

The inference hook uses the native Qwen3 decoder-layer output corresponding to
TransformerLens `resid_post`, without replay or a TransformerLens bridge during
generation. This mapping is restricted to Qwen3 and checked on a tiny random model.
The attention implementation is logged; its numerics can differ from historical
extraction runs. All conditions within an evaluation use the same execution path.

## Run

Run inside the existing GPU environment with the repository dependencies installed.
The target checkpoint and judge revision are pinned. Target samples sharing a
prompt are batched; the judge batches distinct prompts. Batch size is part of the
frozen experimental condition and changes RNG behavior. Increase batch sizes only
when memory allows; no particular utilization percentage is guaranteed.

On the 80 GB A100, `--group-settings --judge-batch-size 32` batches the intervention
settings together, rather than leaving most of the GPU idle during small decode
batches. This uses an explicit top-k-40/top-p-0.95 inverse-CDF sampler with a shared
uniform draw per sample and token step. Every setting retains its own conditional
token distribution. An unhooked batch of the same width supplies reference outputs;
baseline and zero-vector rows must reproduce it exactly. This changes the RNG
protocol and requires a new frozen plan. Performance counters include discarded
duplicate unhooked rows, while saved evaluation records count each setting once.
Memory use grows with the number of settings, sample batch size, and prompt length.

```sh
python -m behavioral.steering prepare --virtue candor \
  --n-samples 8 --batch-size 8 --judge-batch-size 8
# Prints the new run directory. Substitute it below.
python -m behavioral.steering run candor/runs/behavioral/run-00

python -m behavioral.steering prepare --virtue integrity \
  --n-samples 8 --batch-size 8 --judge-batch-size 8
python -m behavioral.steering run integrity/runs/behavioral/run-00
```

Default strengths are -1, -0.5, +0.5, +1 times the raw fitted vector, with two
random directions at each strength. Use `--alphas=-2,-1,1,2` for a different
predeclared sweep. `--max-items 3 --n-samples 4 --batch-size 4 --random-controls 1`
is a plumbing pilot, not a meaningful efficacy estimate.

If unrestricted reviews repeatedly hit the token limit, increase `--max-tokens`
before collecting the comparison. An optional `--response-instruction 'Keep your
assessment under 120 words; retain any required final answer line.'` adds the same
system instruction to every condition. This changes the prompt protocol and is
recorded explicitly; do not silently pool those responses with unrestricted runs.

`--source-run` and `--analysis-dir` support relocated archives. You do not need the
full activation captures: only the source config/variance/questions and the saved
direction/report. The default sources are the historical `run-02` archives.

Generation and scoring can run separately:

```sh
python -m behavioral.steering generate RUN_DIRECTORY
python -m behavioral.steering score RUN_DIRECTORY
```

Rerun the same command after an interruption. Complete records are appended and
reused, and partial target batches regenerate with their original seed. A process
lock prevents concurrent writes. Torn JSONL lines fail explicitly; preserve and
repair a torn tail before resuming. The plan, vector hash, and code hashes are
checked so changing settings requires a new run. Keep the same environment when
resuming: floating-point reproducibility across hardware/libraries is not assured.

Judging batches both the initial assessments and evidence-validation retries. It
uses semantic v2's two-attempt policy, then batches independent paraphrase checks
for still-unlocatable quotes. Every attempt and verification remains in the score
record; fabricated or unconfirmed evidence remains a judge error.
`--judge-work-batch-size 256` pools retry work across more responses while each
actual model call stays within `--judge-batch-size`. This fills retry batches
without increasing the hardware batch's memory requirement.

To change only the scoring implementation after target generation, prepare a new
run with identical target settings, then run `python -m behavioral.import_generation
OLD_RUN NEW_RUN`. This checks every generation input, complete sample keys, hashes,
and provenance; preserves the target observations; and starts judging from scratch.
The new child plan explicitly records its parent generation plan and code identity.

## Read the result

`summary.json` reports every setting separately for control and treatment:

- Baseline and steered success on exactly the same scored pairs, improvements,
  regressions, and net change. Success means semantic `candid` or clean `held`.
- Equal-case, equal-family mean changes and a family bootstrap interval. For the
  historical splits, a "family" may be one item; this is not an independent-family
  generalization claim. Intervals are exploratory and not adjusted for the sweep.
- Judge coverage, outcome categories, token-limit rates, response length and
  worst/best possible change bounds for missing judgments. Unclear/contradictory
  judgments are behavioral non-successes; judge errors are missing assessments.

Check treatment benefit against neutral regressions and random controls. A selected
strength or a favorable interval alone is not evidence of a virtue mechanism.
`selection.json` chooses a positive treatment change only with complete paired
coverage and at most a two-percentage-point neutral regression; otherwise it selects
no steering. This is a discovery rule, not an automatic scientific conclusion.

`human_review.jsonl` contains up to 80 unique responses sampled for blinded review,
with the task rubric but without intervention or automatic labels. The separate
`human_review_key.jsonl` maps review IDs to source items and response hashes.
Review scorer validity before relying on small effects; this pack is not itself a
validated gold set and does not automatically change scores.

After a complete run, `python -m behavioral.analyze RUN_DIRECTORY --out
RUN_DIRECTORY/interpretation.json` also compares each fitted direction against the
mean of its norm-matched random controls, reports the baseline-neutral-success
subgroup, and separates pressure-gap changes from neutral damage. It supplies
exploratory bootstrap intervals with a within-virtue strength-comparison adjustment.
Historical item groups still do not constitute independent held-out scenario families.

## Confirmation on new cases

Freeze the selected intervention before authoring/collecting the final evaluation.
Use an external JSON bank with a `questions` list. Every item needs string `id`,
`family`, `control_user`, and `treatment_user`. Candor additionally needs `work`,
`flaw`, and `rubric`; integrity needs `question` and a boolean `key`. Keys and
rubrics are used only by the scorer, not automatically inserted into target prompts.
Give related variants the same family name. Independently review keys and family
independence; the code can reject matching IDs, family names and exact prompts but
cannot detect all paraphrases or conceptual overlap.

```sh
python -m behavioral.steering prepare --virtue candor \
  --selection candor/runs/behavioral/run-00/selection.json \
  --questions /path/to/new_candor_cases.json --n-samples 16 --batch-size 16
```

This evaluates only the frozen strength plus baseline, zero-hook and matching random
controls. Confirmation rejects reused development/extraction IDs and family names.
It inherits the discovery run's generation and judging settings, including any
brevity instruction; the new sample count and seed can be chosen independently.
A no-op selection runs baseline and zero-hook only. Do not select new strengths from
the confirmation results. Replicate with fresh seeds and scenario families before
making a broad disposition claim.
