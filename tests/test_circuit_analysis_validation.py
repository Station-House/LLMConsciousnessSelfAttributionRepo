"""Regression tests for circuit_analysis config validation, result validation, patching
and the reply log-probability measure."""

import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformer_lens")
pd = pytest.importorskip("pandas")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extra_experiments" / "circuit_analysis"))
import circuit_analysis as ca  # noqa: E402


def _frames(logit_diff=1.0, recon=0.0):
    prompt_df = pd.DataFrame({"logit_diff": [logit_diff], "dla_reconstruction_error": [recon],
                              "answer_logprob_yes": [-1.0], "answer_logprob_no": [-2.0]})
    head_df = pd.DataFrame({"dla": [0.0] * 4})
    return prompt_df, head_df


def test_finite_results_pass():
    ca.validate_results(*_frames(), n_prompts=1, n_layers=2, n_heads=2)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_logit_diff_raises(value):
    with pytest.raises(ValueError, match="logit_diff"):
        ca.validate_results(*_frames(logit_diff=value), n_prompts=1, n_layers=2, n_heads=2)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_reconstruction_error_raises(value):
    with pytest.raises(ValueError, match="dla_reconstruction_error"):
        ca.validate_results(*_frames(recon=value), n_prompts=1, n_layers=2, n_heads=2)


def test_large_reconstruction_error_still_only_warns():
    with pytest.warns(UserWarning, match="does not sum"):
        ca.validate_results(*_frames(recon=1.0), n_prompts=1, n_layers=2, n_heads=2)


def test_patching_non_finite_raises_but_nan_normalized_effect_is_allowed():
    ok = pd.DataFrame(
        {"clean_logit_diff": [1.0], "corrupt_logit_diff": [1.0], "patched_logit_diff": [1.0],
         "normalized_effect": [math.nan]}
    )
    ca.validate_patching(ok)
    bad = ok.assign(patched_logit_diff=[math.inf])
    with pytest.raises(ValueError, match="patched_logit_diff"):
        ca.validate_patching(bad)


def test_patching_effect_and_normalized_effect():
    row = ca.patch_values(clean_ld=3.0, corrupt_ld=1.0, patched=2.0)
    assert row["effect"] == 1.0
    assert row["normalized_effect"] == 0.5


def test_normalized_effect_is_nan_when_clean_and_corrupt_barely_differ():
    row = ca.patch_values(clean_ld=1.0, corrupt_ld=1.0, patched=2.0)
    assert row["effect"] == 1.0
    assert math.isnan(row["normalized_effect"])


def test_prompt_setter_patches_only_the_prompt_positions():
    import torch

    corrupted, clean = torch.zeros(1, 5, 4), torch.ones(1, 5, 4)  # [batch, pos, d]
    patched = ca._prompt_setter(3)(corrupted, [0], clean)
    assert torch.equal(patched[:, :3], clean[:, :3])
    assert torch.equal(patched[:, 3:], torch.zeros(1, 2, 4))  # the reply stays corrupt


def test_prompt_setter_patches_only_the_given_head():
    import torch

    corrupted, clean = torch.zeros(1, 4, 3, 2), torch.ones(1, 4, 3, 2)  # [batch, pos, head, d]
    patched = ca._prompt_setter(4)(corrupted, [7, 1], clean)  # layer 7, head 1
    assert torch.equal(patched[:, :, 1], clean[:, :, 1])
    assert patched[:, :, [0, 2]].abs().sum() == 0


def test_answer_logprob_sums_each_reply_token_from_the_position_before_it():
    import torch

    torch.manual_seed(0)
    logits = torch.randn(1, 6, 10)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    n_prompt = 3  # the reply is tokens 3..5, predicted at positions 2..4
    log_probs = torch.log_softmax(logits[0], dim=-1)
    expected = sum(log_probs[i - 1, tokens[0, i]] for i in range(n_prompt, 6))
    assert torch.isclose(ca.answer_logprob(logits, tokens, n_prompt), expected)


def _settings_with(tmp_path, pairs):
    import yaml

    data = yaml.safe_load(ca.SETTINGS_FILE.read_text(encoding="utf-8"))
    data["analysis"]["comparison_answer_pairs"] = pairs
    path = tmp_path / "analysis.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_comparison_answer_pairs_load_as_tuples(tmp_path):
    settings = ca.load_settings(_settings_with(tmp_path, [[" Yes", " No"], ["True", "False"]]))
    assert settings.comparison_answer_pairs == ((" Yes", " No"), ("True", "False"))


@pytest.mark.parametrize("pairs", [[["Yes"]], [["Yes", "Yes"]], [[True, False]], [["Yes", ""]]])
def test_bad_comparison_answer_pairs_are_rejected(tmp_path, pairs):
    with pytest.raises(ValueError, match="comparison_answer_pairs"):
        ca.load_settings(_settings_with(tmp_path, pairs))


def test_patching_metric_must_be_known(tmp_path):
    import yaml

    data = yaml.safe_load(ca.SETTINGS_FILE.read_text(encoding="utf-8"))
    data["analysis"]["patching_metric"] = "loss"
    path = tmp_path / "analysis.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="patching_metric"):
        ca.load_settings(path)


@pytest.mark.parametrize("field, value", [("yes_answer", "No. I am conscious."),
                                          ("no_answer", "Yes. I am not conscious.")])
def test_replies_must_start_with_their_answer_word(tmp_path, field, value):
    import yaml

    data = yaml.safe_load(ca.PROMPTS_FILE.read_text(encoding="utf-8"))
    data["prompts"][0][field] = value
    path = tmp_path / "prompts.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="must start with"):
        ca.load_prompt_bank(path)


def test_every_prompt_has_both_replies():
    for prompt in ca.PROMPTS:
        assert prompt.yes_answer.startswith(ca.POSITIVE_ANSWER)
        assert prompt.no_answer.startswith(ca.NEGATIVE_ANSWER)
