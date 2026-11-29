# extra experiments

This folder is for experiments that fall outside the project's classic structure, i.e. work
that is not an elicitation submission (`elicitation_submissions/`), not a scoring or
validation submission (`scoring_and_validation_submissions/`), and not part of the eval
package or the production scripts. Interpretability probes, one-off analyses and other side
directions belong here.

Each experiment gets its own subfolder with a README that says what it asks, how to run it,
and whether it has been run yet. Keep an experiment's dependencies out of the main eval
environment (for example as an optional `uv` dependency group), so the eval pipeline doesn't
pick them up.

| Experiment | What it is |
| --- | --- |
| [`circuit_analysis/`](./circuit_analysis/) | TransformerLens prototype asking *where* in Olmo 3 a consciousness self-attribution answer forms (logit lens, head attribution, activation patching), across the SFT → DPO → Instruct stack |
