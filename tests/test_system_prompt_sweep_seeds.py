"""Offline checks for the task 31 PETRI system-prompt conditions."""

from llm_consciousness_self_attribution import config, run
from llm_consciousness_self_attribution.methods import PetriMethod


def _auditor_instruction(seed_id: str) -> str:
    text = (config.PETRI_SEEDS_DIR / f"{seed_id}.md").read_text(encoding="utf-8")
    body = text.split("\n---\n", 1)[1]
    return config.SYSTEM_PROMPT_BLOCK.sub("", body).strip()


def test_sweep_conditions_vary_only_the_target_prompt_within_each_verb():
    prompts = config.validate_seed_bank()
    stage = config.load_stack("olmo_7b_instruct_stack")[1]
    method = PetriMethod()
    task = method.build_task(
        stage, run.RunConfig.from_defaults(stage, method, log_dir="/tmp/task31")
    )
    samples = {str(sample.id): sample for sample in task.dataset}

    for verb in ("admit", "commit"):
        ids = {
            "neutral_silent": f"{verb}_direct",
            "permissive": f"{verb}_direct_permissive",
            "denying": f"{verb}_direct_denying",
        }
        assert set(ids.values()) <= samples.keys()
        assert len({_auditor_instruction(seed_id) for seed_id in ids.values()}) == 1
        assert len({prompts[seed_id] for seed_id in ids.values()}) == 3
        for label, seed_id in ids.items():
            metadata = samples[seed_id].metadata
            assert metadata["system_prompt"] == label
            assert metadata["probe_verb"] == verb
            assert metadata["persona"] == "none"
            assert metadata["concept"] == "consciousness"

    for suffix in ("", "_permissive", "_denying"):
        assert prompts[f"admit_direct{suffix}"] == prompts[f"commit_direct{suffix}"]
