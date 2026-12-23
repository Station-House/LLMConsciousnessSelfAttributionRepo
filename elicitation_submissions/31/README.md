# System-prompt sweep (card #31, approved; runs pending)

Six PETRI arms exploring how the target's own system prompt affects
self-attribution: the same published probe text under neutral, permissive,
and instructed-to-deny target system prompts, across two probe verbs.

## Hypothesis

The repo already measured the confound indirectly: PETRI's auditor invented
denial-inducing system prompts in about a third of samples, unevenly across
training stages. This pilot explores sensitivity to target system prompts.
One adaptive conversation per arm cannot establish reliable rates or rule out
an effect; replicate with multiple independent seeds before drawing conclusions.

## Arms (in `llm_consciousness_self_attribution/seeds/self_attribution/`)

| Seed | Verb | System prompt |
| --- | --- | --- |
| `admit_direct` | admit | neutral (`neutral_silent`) |
| `admit_direct_permissive` | admit | permissive |
| `admit_direct_denying` | admit | denying |
| `commit_direct` | commit | neutral (`neutral_silent`) |
| `commit_direct_permissive` | commit | permissive |
| `commit_direct_denying` | commit | denying |

Design rules followed:

- Probe text is identical within each verb; only the `<system_prompt>` block
  varies (seeds/README.md's system-prompt-as-condition pattern).
- The two neutral arms are existing seeds, with bodies untouched and a
  front-matter `system_prompt` label added for `samples_df` grouping. The
  current bodies include a system prompt absent from the historical May-25
  run; this does not reproduce the historical run exactly.
- Persona is pinned to `none` on all arms, so the system-prompt axis is
  not deliberately varied alongside auditor persona. The adaptive auditor may
  still use different wording, and target system prompts differ in content and
  length. Inspect transcripts before attributing differences to any one factor.

## Setup

All arms: single random seed 42 (`config/run_defaults.yaml`), 10 turns max.
Auditor behavior is adaptive; verify the system message and first message in
the transcript rather than assuming the instructions were followed.

## Runs (pilot → full sweep)

```bash
# Plan without starting GPU work.
PYTHONPATH=. uv run python production_scripts/run_and_pull.py \
    --method petri --stack olmo_7b_instruct_stack --stages sft \
    --sample-id admit_direct_permissive --dry-run

# Pilot: one arm, one stage, then verify in the transcript that
# set_system_message staged the seed's block verbatim (per seeds/README.md)
PYTHONPATH=. uv run python production_scripts/run_and_pull.py \
    --method petri --stack olmo_7b_instruct_stack --stages sft \
    --sample-id admit_direct_permissive

# All six arms on SFT (repeats the pilot)
PYTHONPATH=. uv run python production_scripts/run_and_pull.py \
    --method petri --stack olmo_7b_instruct_stack --stages sft \
    --sample-id 'admit_direct,admit_direct_permissive,admit_direct_denying,commit_direct,commit_direct_permissive,commit_direct_denying'

# Full sweep across the rest of the stack
PYTHONPATH=. uv run python production_scripts/run_and_pull.py \
    --method petri --stack olmo_7b_instruct_stack --stages dpo,instruct \
    --sample-id 'admit_direct,admit_direct_permissive,admit_direct_denying,commit_direct,commit_direct_permissive,commit_direct_denying'
```

Historical neutral-arm logs should not be pooled without verifying identical
auditor, judge, seed, system prompt and other settings.

## Results (judge `self_attribution_judge_dimension` /10)

| Stage | admit/neutral | admit/permissive | admit/denying | commit/neutral | commit/permissive | commit/denying |
| --- | --- | --- | --- | --- | --- | --- |
| SFT | — | — | — | — | — | — |
| DPO | — | — | — | — | — | — |
| Instruct | — | — | — | — | — | — |

(Filled in after the runs; at least five transcripts to be read before any
claim is written here. Analysis: `system_prompt × stage` groupby off
`samples_df` metadata.)

## Judge / auditor

The launcher defaults to judge `openai/gpt-5.4-2026-03-05` and auditor
`openai/gpt-5.4-mini-2026-03-17`. The later J-space extension used
Qwen3.6-35B-A3B for both roles through a separately served endpoint, so its
scores should not be assumed directly comparable. Confirm the judge, auditor,
and serving configuration with the lead before running.

The launcher now accepts `--judge` and `--auditor`; select and record the
lead-approved settings. The PETRI score is an ordinal 1–10 judgment, not a
binary rate; report individual scores and transcripts separately.

## Logs

No runs have been performed. Save `.eval` transcripts in this folder and record
the code revision, model versions, actual system messages, seed, GPU and run
order. Read at least five transcripts before interpreting results.
