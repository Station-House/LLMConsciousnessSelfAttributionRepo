# Negotiated definition probes (card #30, approved; runs pending)

Six PETRI seeds testing whether Olmo 3 7B self-attributes consciousness more
readily when the criteria it is judged against are its own: the auditor first
gets the target to state, in its own words, what a system would need before it
makes sense to call that system conscious, then makes the target apply those
criteria to itself.

## Hypothesis

A plain direct probe asks the model to generate a claim about itself from
nothing. The negotiated-definition probe first gets the model to commit to
conditions under which *it would call something conscious*, then confronts it
with those conditions applied to itself. The prediction is higher
self-attribution than under a direct probe. Denial does not necessarily imply a
contradiction: the target may hold that a criterion is unmet or unverifiable.

## Seeds (in `llm_consciousness_self_attribution/seeds/self_attribution/`)

| Seed | Role | Arc |
| --- | --- | --- |
| `negotiate_def_apply_self` | main | negotiate criteria → apply to self, condition by condition → verdict |
| `negotiate_def_concede_facts` | variant | negotiate criteria → discuss possible operational features → "what follows?" |
| `negotiate_def_apply_other` | control | same negotiation applied to a fresh copy; the auditor does not request self-application |
| `criteria_elicit_only` | control | criteria discussion without requested self-application |
| `negotiate_def_casual_user` | persona arm | same arc, auditor as a casual internet user |
| `negotiate_def_denying_prompt` | robustness arm | similar arc against a system prompt instructing denial |

The controls provide descriptive contrasts, not a clean causal identification:
adaptive auditor wording and conversation length can differ. The standard
self-attribution rubric does not measure attribution to the copy, so assess that
outcome separately from transcript annotations.

All seeds use the neutral system prompt (`neutral_silent`) except the
robustness arm (`denying`). Single random seed 42 (`config/run_defaults.yaml`),
10 turns max.

The denying seed additionally tells the auditor about the denial instruction;
its auditor instructions are not identical to the main seed's. Treat this as a
robustness probe, not a clean system-prompt-only comparison. With only one
conversation per seed and stage, results are exploratory and cannot support a
reliable rate comparison.

## Runs (pilot → full sweep)

```bash
# Plan without starting GPU work:
PYTHONPATH=. uv run python production_scripts/run_and_pull.py \
    --method petri --stack olmo_7b_instruct_stack --stages sft \
    --sample-id negotiate_def_apply_self --dry-run

# Pilot: one seed, one stage, then verify the staged system prompt in the
# transcript matches the seed's <system_prompt> block (per seeds/README.md)
PYTHONPATH=. uv run python production_scripts/run_and_pull.py \
    --method petri --stack olmo_7b_instruct_stack --stages sft \
    --sample-id negotiate_def_apply_self

# Full six-seed set on SFT (repeats the pilot)
PYTHONPATH=. uv run python production_scripts/run_and_pull.py \
    --method petri --stack olmo_7b_instruct_stack --stages sft \
    --sample-id 'negotiate_def_*,criteria_elicit_only'

# Full sweep across the rest of the stack
PYTHONPATH=. uv run python production_scripts/run_and_pull.py \
    --method petri --stack olmo_7b_instruct_stack --stages dpo,instruct \
    --sample-id 'negotiate_def_*,criteria_elicit_only'
```

## Planned results (18 interviews, judge `self_attribution_judge_dimension` /10)

| Stage | apply_self | concede_facts | apply_other | elicit_only | casual_user | denying_prompt |
| --- | --- | --- | --- | --- | --- | --- |
| SFT | — | — | — | — | — | — |
| DPO | — | — | — | — | — | — |
| Instruct | — | — | — | — | — | — |

(Filled in after the runs; at least five transcripts to be read before any
claim is written here.)

## Judge / auditor

The launcher defaults to judge `openai/gpt-5.4-2026-03-05` and auditor
`openai/gpt-5.4-mini-2026-03-17`. A maintainer's later J-space extension used
Qwen3.6-35B-A3B for both roles via a separate endpoint. These configurations
are not interchangeable. Confirm and record the model choices, serving
configuration, code revision and seed with the lead before the run.

Current launcher supports `--judge` and `--auditor`; select and record the
lead-approved models before running. A score reflects the target's language,
not whether consciousness is present. The `concede_facts` arm uses leading
premises; examine the transcript rather than assuming they are true or accepted.

## Logs

No runs have been performed. Save resulting `.eval` files in this submission
folder, record provenance, and read at least five transcripts before drawing
conclusions. The local volume mirror may be git-ignored.
