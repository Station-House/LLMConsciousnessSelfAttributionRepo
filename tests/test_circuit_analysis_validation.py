"""Regression tests for circuit_analysis result validation (non-finite values)."""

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
