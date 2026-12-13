"""Regression tests for circuit_analysis result validation and patching arithmetic."""

import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformer_lens")
pd = pytest.importorskip("pandas")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extra_experiments" / "circuit_analysis"))
import circuit_analysis as ca  # noqa: E402


def _frames(logit_diff=1.0, recon=0.0):
    prompt_df = pd.DataFrame({"logit_diff": [logit_diff], "dla_reconstruction_error": [recon]})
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


def test_whole_layer_patch_replaces_every_position():
    import torch

    corrupted, clean = torch.zeros(1, 3, 4), torch.ones(1, 3, 4)
    assert torch.equal(ca._whole_activation_setter(corrupted, [0], clean), clean)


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
