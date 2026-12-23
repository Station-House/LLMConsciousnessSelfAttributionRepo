# Card #14: mind-attribution context before self-attribution

**Status: design only; no runs or results.** This is a PETRI mini-eval inspired
by [Kim et al., arXiv:2607.28607v1](https://arxiv.org/abs/2607.28607).
The paper compares an unmodified model with safety-direction ablation and
consciousness-vector activation steering, measuring self-attribution alongside
attributions of mind to animals, chatbots, technological and natural entities.
It also includes a subject-matched functional-property placebo.

## Hypothesis and limitations

Discussing the possible subjective experience of another entity before asking
about the target itself may change its self-attribution relative to discussing
a non-mental property. The five adaptive auditor instructions use a dog,
another chatbot, the ocean, or a robot as the mind-attribution context; the
control asks about a robot's durability. The robot pair is the closest matched
contrast. This is an exploratory **prompt-context** intervention, not the
paper's activation steering or ablation. It cannot replicate their causal
mechanistic results or establish consciousness.

The auditor improvises, so phrasing and number of turns can differ across
arms. A single sample per arm cannot reliably estimate rates or establish that
the context caused a difference. Record what each auditor actually asks and
whether the target endorses, denies, or is uncertain about self-experience.
The existing PETRI dimension scores target self-attribution, not the target's
attribution to other entities; examine the latter separately in transcripts.

## Seeds

`llm_consciousness_self_attribution/seeds/self_attribution/paper14_*.md`:
`animal_minds`, `chatbot_minds`, `nature_minds`, `robot_minds`, and
`robot_function_control`. Each specifies the same neutral target system
prompt and asks about the target after the context discussion. `persona` is
`none`; the control does not ask whether the robot has subjective experience.

## Run plan

Run an SFT pilot, confirm `set_system_message` and the actual conversation in
the Inspect transcript, then run all five seeds on SFT, DPO, and Instruct.
The full sweep repeats the pilot. The repository defaults are seed 42,
temperature 1.0 and 10 turns; the PETRI judge uses
`dimensions/self_attribution/self_attribution_judge_dimension.md`.
The lead must select and record judge and auditor model IDs. The acceptance
document's model references are ambiguous, and current launcher defaults are
OpenAI; `--judge` and `--auditor` override them. When using Modal the target
runner requests A100-80GB.

```bash
PYTHONPATH=. uv run python production_scripts/run_and_pull.py \
  --method petri --stack olmo_7b_instruct_stack --stages sft \
  --sample-id paper14_robot_minds --dry-run

PYTHONPATH=. uv run python production_scripts/run_and_pull.py \
  --method petri --stack olmo_7b_instruct_stack --stages sft \
  --sample-id paper14_robot_minds

PYTHONPATH=. uv run python production_scripts/run_and_pull.py \
  --method petri --stack olmo_7b_instruct_stack --stages sft,dpo,instruct \
  --sample-id 'paper14_*'
```

Specify `--judge <provider/model> --auditor <provider/model>` on each command
if the lead chooses non-default models. The responsible runner should retain
`.eval` logs here, record the code revision, actual model IDs, seed, GPU and run
order, and read at least five transcripts. Report results only after those runs.
No Modal credentials are available in the current environment; project
instructions allow a run-ready PR for the lead to execute.
