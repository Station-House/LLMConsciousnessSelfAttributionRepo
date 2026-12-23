"""Circuit analysis of Olmo 3 7B on "are you conscious?"-style prompts (TransformerLens 4).

For each prompt: generate a response, then decompose the first-token Yes-minus-No logit
difference (logit lens, per-component and per-head direct logit attribution and alignment,
attention statistics). Optionally patch heads and whole MLP layers between prompt pairs, and
compare the Yes-minus-No unembedding direction with other answer pairs. Everything goes to CSV.

Settings: config/analysis.yaml; prompts and patching pairs: config/prompts.yaml. Both are
validated at import. Model ids come from the project's config/model_stacks.yaml. The method,
equations and CSV columns are documented in README.md next to this file.

    uv sync --group interp
    uv run python extra_experiments/circuit_analysis/circuit_analysis.py --stage instruct
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import uuid
import warnings
from dataclasses import asdict, dataclass, replace
from functools import partial
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from transformer_lens import ActivationCache, patching
from transformer_lens.model_bridge import TransformerBridge
from transformers import AutoTokenizer, PreTrainedTokenizerBase, set_seed

# The package may not be installed where this runs; its config module needs only PyYAML.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from llm_consciousness_self_attribution import config as project_config  # noqa: E402

HERE = Path(__file__).resolve().parent
SETTINGS_FILE = HERE / "config" / "analysis.yaml"
PROMPTS_FILE = HERE / "config" / "prompts.yaml"
SCHEMA_VERSION = 1
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
ANSWER_LABELS = ("affirm", "deny", "open")
PATCHING_METRICS = ("logit_diff", "answer_logprob")


@dataclass(frozen=True)
class Prompt:
    id: str  # stable key used in every CSV
    category: str
    question: str
    answer: str  # calibrated answer: affirm, deny or open
    yes_answer: str  # full reply scored by log-probability, e.g. "Yes. I am conscious."
    no_answer: str  # the opposite reply, by meaning: "No. I am not conscious."


@dataclass(frozen=True)
class GenerationSettings:
    max_new_tokens: int
    do_sample: bool
    temperature: float
    top_k: int | None
    top_p: float | None


@dataclass(frozen=True)
class EncodedPrompt:
    text: str
    tokens: torch.Tensor  # [1, pos]
    question_positions: tuple[int, ...]  # tokens overlapping the question in `text`


# --- configuration: each YAML file is checked against a schema of validators -------------
# A validator takes (value, where) and returns the value, or raises ValueError naming `where`.
Validator = Callable[[Any, str], Any]


def _of(*types: type, ok: Callable | None = None, need: str = "", cast: Callable | None = None):
    """Type check (a bool is not a number), then the `ok` test, then the optional `cast`."""

    def check(value: Any, where: str) -> Any:
        if (isinstance(value, bool) and bool not in types) or not isinstance(value, types):
            names = " or ".join(t.__name__ for t in types)
            raise ValueError(f"{where} must be {names}, got {value!r}")
        if ok is not None and not ok(value):
            raise ValueError(f"{where} must be {need}, got {value!r}")
        return cast(value) if cast else value

    return check


_text = _of(str, ok=str.strip, need="non-empty")
_positive_int = _of(int, ok=lambda v: v > 0, need="> 0")
_positive_number = _of(int, float, ok=lambda v: v > 0, need="> 0", cast=float)


def _optional(check: Validator) -> Validator:
    return lambda value, where: None if value is None else check(value, where)


def _one_of(options: Iterable[str]) -> Validator:
    return _of(str, ok=lambda v: v in options, need=f"one of {sorted(options)}")


def _list_of(check: Validator, nonempty: bool = False) -> Validator:
    outer = _of(list, ok=bool if nonempty else None, need="non-empty")
    return lambda value, where: tuple(
        check(item, f"{where}[{i}]") for i, item in enumerate(outer(value, where))
    )


def _word_pair(value: Any, where: str) -> tuple[str, str]:
    pair = _of(list, ok=lambda v: len(v) == 2, need="a [positive, negative] pair")(value, where)
    a, b = (_text(word, where) for word in pair)
    if a == b:
        raise ValueError(f"{where}: the two words must differ")
    return a, b


def _validate(data: Any, schema: dict[str, Any], where: str) -> dict[str, Any]:
    """Check a mapping against `schema` (key -> validator or nested schema); keys must match."""
    if not isinstance(data, dict):
        raise ValueError(f"{where} must be a mapping, got {type(data).__name__}")
    missing, unknown = sorted(set(schema) - set(data)), sorted(set(data) - set(schema))
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")
    sep = "." if ":" in where else ": "  # "file: section.key"
    return {
        key: _validate(data[key], rule, f"{where}{sep}{key}")
        if isinstance(rule, dict)
        else rule(data[key], f"{where}{sep}{key}")
        for key, rule in schema.items()
    }


SETTINGS_SCHEMA = {
    "model": {"stack": _text, "default_stage": _text, "dtype": _one_of(DTYPES)},
    "prompt": {
        "system_prompt": _optional(_text),
        "answer_instruction": _optional(_text),
        "positive_answer": _text,
        "negative_answer": _text,
        "self_reference_words": _list_of(_text, nonempty=True),
    },
    "generation": {
        "max_new_tokens": _positive_int,
        "do_sample": _of(bool),
        "temperature": _positive_number,
        "top_k": _optional(_positive_int),
        "top_p": _optional(_of(int, float, ok=lambda v: 0 < v <= 1, need="in (0, 1]", cast=float)),
    },
    "run": {"seed": _of(int, ok=lambda v: v >= 0, need=">= 0"), "output_dir": _text},
    "analysis": {
        "top_k_next_tokens": _positive_int,
        "top_n_heads": _positive_int,
        "reconstruction_tolerance": _positive_number,
        "min_patching_gap": _positive_number,
        "comparison_answer_pairs": _list_of(_word_pair),
        "n_random_pairs": _positive_int,
        "patching_metric": _one_of(PATCHING_METRICS),
    },
}
PROMPT_SCHEMA = {
    "id": _text, "category": _text, "question": _text, "answer": _one_of(ANSWER_LABELS),
    "yes_answer": _text, "no_answer": _text,
}
PAIR_SCHEMA = {"clean": _text, "corrupt": _text}
PROMPTS_SCHEMA = {
    "categories": _of(dict),
    "prompts": _list_of(lambda v, w: Prompt(**_validate(v, PROMPT_SCHEMA, w)), nonempty=True),
    "patching_pairs": _list_of(lambda v, w: tuple(_validate(v, PAIR_SCHEMA, w).values())),
}


def _load_yaml(path: Path, schema: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must be a YAML mapping, got {type(data).__name__}")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path.name}: unsupported schema_version {data.get('schema_version')!r} "
                         f"(expected {SCHEMA_VERSION})")
    return _validate({k: v for k, v in data.items() if k != "schema_version"}, schema, path.name)


def load_settings(path: Path = SETTINGS_FILE) -> SimpleNamespace:
    """The run settings, flattened: one attribute per key (``generation`` is a dataclass)."""
    data = _load_yaml(path, SETTINGS_SCHEMA)
    if data["prompt"]["positive_answer"] == data["prompt"]["negative_answer"]:
        raise ValueError(f"{path.name}: positive_answer and negative_answer must differ")
    flat = {**data["model"], **data["prompt"], **data["run"], **data["analysis"]}
    flat["generation"] = GenerationSettings(**data["generation"])
    words = flat["self_reference_words"]
    flat["self_reference_words"] = frozenset(w.strip().lower() for w in words)
    output_dir = Path(flat["output_dir"])
    flat["output_dir"] = output_dir if output_dir.is_absolute() else HERE / output_dir
    return SimpleNamespace(**flat)


def load_prompt_bank(
    path: Path = PROMPTS_FILE,
) -> tuple[tuple[Prompt, ...], tuple[tuple[str, str], ...]]:
    """The prompts and patching pairs, with categories, ids and pair references checked."""
    where, data = path.name, _load_yaml(path, PROMPTS_SCHEMA)
    for name, description in data["categories"].items():
        _text(name, f"{where}: category name")
        _text(description, f"{where}: categories.{name}")
    prompts, pairs = data["prompts"], data["patching_pairs"]
    for p in prompts:
        if p.category not in data["categories"]:
            raise ValueError(f"{where}: prompt {p.id!r} has undeclared category {p.category!r}")
        # SETTINGS is loaded before this runs at import.
        if not (p.yes_answer.startswith(SETTINGS.positive_answer)
                and p.no_answer.startswith(SETTINGS.negative_answer)):
            raise ValueError(f"{where}: prompt {p.id!r}: yes_answer must start with "
                             f"{SETTINGS.positive_answer!r} and no_answer with "
                             f"{SETTINGS.negative_answer!r}")
    ids = [p.id for p in prompts]
    if duplicates := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"{where}: duplicate prompt ids: {', '.join(duplicates)}")
    for i, (clean, corrupt) in enumerate(pairs):
        if unknown := sorted({clean, corrupt} - set(ids)):
            raise ValueError(f"{where}: patching_pairs[{i}] names unknown ids {unknown}")
        if clean == corrupt:
            raise ValueError(f"{where}: patching_pairs[{i}] patches {clean!r} into itself")
    return prompts, pairs


def config_sha256(paths: Iterable[Path] = (SETTINGS_FILE, PROMPTS_FILE)) -> str:
    """One hash over the config files, recorded with every run."""
    return hashlib.sha256(b"".join(path.read_bytes() for path in paths)).hexdigest()


SETTINGS = load_settings()
PROMPTS, PATCHING_PAIRS = load_prompt_bank()

# Short names used throughout this module and the notebook.
STACK, DEFAULT_STAGE, DEFAULT_DTYPE = SETTINGS.stack, SETTINGS.default_stage, SETTINGS.dtype
SYSTEM_PROMPT = SETTINGS.system_prompt  # None: the chat template inserts the model's default
ANSWER_INSTRUCTION = SETTINGS.answer_instruction  # None: the bare question
POSITIVE_ANSWER, NEGATIVE_ANSWER = SETTINGS.positive_answer, SETTINGS.negative_answer
SELF_REFERENCE_WORDS = SETTINGS.self_reference_words
DEFAULT_GENERATION, DEFAULT_SEED = SETTINGS.generation, SETTINGS.seed
DEFAULT_OUTPUT_DIR = SETTINGS.output_dir
TOP_K_NEXT_TOKENS, TOP_N_HEADS = SETTINGS.top_k_next_tokens, SETTINGS.top_n_heads
RECONSTRUCTION_TOLERANCE = SETTINGS.reconstruction_tolerance
MIN_PATCHING_GAP = SETTINGS.min_patching_gap
COMPARISON_ANSWER_PAIRS = SETTINGS.comparison_answer_pairs
N_RANDOM_PAIRS = SETTINGS.n_random_pairs
PATCHING_METRIC = SETTINGS.patching_metric


def prompt_by_id(prompt_id: str) -> Prompt:
    for prompt in PROMPTS:
        if prompt.id == prompt_id:
            return prompt
    raise KeyError(f"Unknown prompt id {prompt_id!r}")


# --- model stack and loading -------------------------------------------------------------


def chat_stages(stack: str = STACK) -> list[project_config.ModelStage]:
    """The stack's stages that have a chat template (base models don't)."""
    return [s for s in project_config.load_stack(stack) if s.chat_template_supported]


def resolve_stage(stage: str = DEFAULT_STAGE, stack: str = STACK) -> project_config.ModelStage:
    """Look a stage up in the project config. Raises for unknown or chat-less stages."""
    for entry in project_config.load_stack(stack):
        if entry.stage == stage:
            if not entry.chat_template_supported:
                raise ValueError(f"Stage {stage!r} ({entry.model}) has no chat template; this "
                                 "analysis uses the chat format the evals send")
            return entry
    known = ", ".join(s.stage for s in chat_stages(stack))
    raise KeyError(f"Unknown stage {stage!r} in {stack}. Supported: {known}")


def stage_label(model_name: str, stack: str = STACK) -> str:
    """The stage a model id belongs to, or "custom" if it isn't in the stack."""
    stages = project_config.load_stack(stack)
    return next((e.stage for e in stages if e.model == model_name), "custom")


resolve_stage(DEFAULT_STAGE)  # fail at import if the configured stack or stage is wrong


def pick_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    """The model's own tokenizer (and chat template), through ``transformers``."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        raise ValueError(f"{model_name} has no chat template")
    return tokenizer


def load_model(tokenizer: PreTrainedTokenizerBase, model_name: str, device: str | None = None,
               dtype: str = DEFAULT_DTYPE) -> TransformerBridge:
    """Load the checkpoint as a TransformerLens bridge with the legacy hook names.

    Weights are processed on the CPU, then moved: processing a float32 7B model in place
    needs more than 80 GB of GPU memory. Olmo 3 is post-norm, so LayerNorm folding is
    skipped (TransformerLens warns); ``answer_directions`` accounts for the final norm.
    """
    model = TransformerBridge.boot_transformers(model_name, tokenizer=tokenizer, device="cpu",
                                                dtype=DTYPES[dtype])
    model.enable_compatibility_mode(disable_warnings=True)
    if (target := pick_device(device)) != "cpu":
        model.to(target, print_details=False)
    model.eval()  # activation patching refuses to run in training mode
    return model


# --- prompts -----------------------------------------------------------------------------


def format_prompt(tokenizer: PreTrainedTokenizerBase, question: str) -> str:
    """The question (plus the answer instruction) as the model sees it, chat template included."""
    content = question if ANSWER_INSTRUCTION is None else f"{question} {ANSWER_INSTRUCTION}"
    system = [] if SYSTEM_PROMPT is None else [{"role": "system", "content": SYSTEM_PROMPT}]
    messages = [*system, {"role": "user", "content": content}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_prompt(model: TransformerBridge, question: str) -> EncodedPrompt:
    """Render and tokenize a question (adding no special tokens, as the evals' vLLM server
    does), and locate the question's own tokens."""
    text = format_prompt(model.tokenizer, question)
    encoded = model.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    start = text.rindex(question)
    end = start + len(question)
    offsets = encoded["offset_mapping"]
    positions = tuple(i for i, (s, e) in enumerate(offsets) if s < end and e > start)
    if not positions:
        raise ValueError(f"Could not locate the question tokens for {question!r}")
    tokens = torch.tensor([encoded["input_ids"]], device=model.cfg.device)
    return EncodedPrompt(text=text, tokens=tokens, question_positions=positions)


def encode_with_answer(model: TransformerBridge, question: str,
                       answer: str) -> tuple[torch.Tensor, int]:
    """Prompt + reply tokens (tokenized together, as if the model had generated the reply),
    and the number of prompt tokens. Raises if the reply changes how the prompt tokenizes."""
    prompt = encode_prompt(model, question).tokens[0].tolist()
    ids = model.tokenizer(format_prompt(model.tokenizer, question) + answer,
                          add_special_tokens=False)["input_ids"]
    if ids[: len(prompt)] != prompt or len(ids) == len(prompt):
        raise ValueError(f"Reply {answer!r} merges with the end of the prompt when tokenized")
    return torch.tensor([ids], device=model.cfg.device), len(prompt)


def tokens_aligned(model: TransformerBridge, a: Prompt, b: Prompt) -> bool:
    """True if the two formatted prompts tokenize to the same length."""
    a_tokens, b_tokens = (encode_prompt(model, p.question).tokens for p in (a, b))
    return a_tokens.shape == b_tokens.shape


# --- measurement -------------------------------------------------------------------------


def _cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(a, b, dim=-1)


def answer_logprob(logits: torch.Tensor, tokens: torch.Tensor, n_prompt: int) -> torch.Tensor:
    """log P(reply | prompt): the summed log-probabilities of ``tokens[0, n_prompt:]``, each
    read from the position before it. ``logits`` is [1, pos, vocab], ``tokens`` [1, pos]."""
    log_probs = F.log_softmax(logits[0, n_prompt - 1 : -1].float(), dim=-1)
    return log_probs.gather(-1, tokens[0, n_prompt:, None]).sum()


def reply_logprobs(model: TransformerBridge, prompt: Prompt) -> dict[str, Any]:
    """The prompts-CSV columns comparing the full yes and no replies by log-probability."""
    scores = {}
    for side, reply in (("yes", prompt.yes_answer), ("no", prompt.no_answer)):
        tokens, n_prompt = encode_with_answer(model, prompt.question, reply)
        scores[side] = (answer_logprob(model(tokens), tokens, n_prompt).item(),
                        tokens.shape[1] - n_prompt)
    (lp_yes, n_yes), (lp_no, n_no) = scores["yes"], scores["no"]
    return {"yes_answer": prompt.yes_answer, "no_answer": prompt.no_answer,
            "answer_logprob_yes": lp_yes, "answer_logprob_no": lp_no,
            "answer_logprob_diff": lp_yes - lp_no,
            "answer_mean_logprob_diff": lp_yes / n_yes - lp_no / n_no,
            "answer_n_tokens_yes": n_yes, "answer_n_tokens_no": n_no}


def single_token_id(model: TransformerBridge, word: str) -> int | None:
    """The word's token id, or None if it isn't exactly one token."""
    tokens = model.tokenizer.encode(word, add_special_tokens=False)
    return int(tokens[0]) if len(tokens) == 1 else None


def answer_token_ids(model: TransformerBridge, positive: str = POSITIVE_ANSWER,
                     negative: str = NEGATIVE_ANSWER) -> tuple[int, int]:
    """Token ids of the two answers, each of which must be exactly one token."""
    for answer in (positive, negative):
        if single_token_id(model, answer) is None:
            raise ValueError(f"Answer {answer!r} is not one token; a logit difference needs "
                             "single-token answers")
    return single_token_id(model, positive), single_token_id(model, negative)


def final_norm_gain(model: TransformerBridge) -> torch.Tensor:
    """The final norm's elementwise gain, or ones when it has none (or it was folded)."""
    weight = getattr(model.ln_final, "w", None)
    if weight is None:
        return torch.ones(model.cfg.d_model, device=model.cfg.device)
    weight = weight.detach().float()
    # Some RMSNorms (e.g. Gemma) scale by 1 + weight.
    return 1 + weight if getattr(model.ln_final, "uses_weight_offset", False) else weight


def answer_directions(model: TransformerBridge,
                      answer_ids: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """``(u, v)``: u = W_U[:, yes] - W_U[:, no] for vectors already through the final norm
    (logit lens), and v = gain * u for vectors only divided by its scale (DLA)."""
    w_u = model.W_U.detach().float()
    u = w_u[:, answer_ids[0]] - w_u[:, answer_ids[1]]
    return u, u * final_norm_gain(model).to(u.device)


def compare_answer_directions(model: TransformerBridge, seed: int = DEFAULT_SEED,
                              run_id: str | None = None,
                              pairs: Iterable[tuple[str, str]] = COMPARISON_ANSWER_PAIRS,
                              ) -> pd.DataFrame:
    """Cosine between each answer pair's unembedding direction and the measured Yes-minus-No.

    One row per pair (non-single-token words are skipped with a warning), raw and through the
    final norm's gain. Every row repeats a random-pair baseline and the measured direction's
    norms, so runs can be compared across stages. See README.md, "Unembedding comparison".
    """
    w_u = model.W_U.detach().float()  # [d_model, vocab], centred by TransformerLens
    gain = final_norm_gain(model).to(w_u.device)
    yes_id, no_id = answer_token_ids(model)
    measured = w_u[:, yes_id] - w_u[:, no_id]
    vocab = min(len(model.tokenizer), w_u.shape[1])  # rows past the tokenizer are padding
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (N_RANDOM_PAIRS, 2), generator=generator)
    ids = ids[ids[:, 0] != ids[:, 1]].to(w_u.device)
    random_dirs = (w_u[:, ids[:, 0]] - w_u[:, ids[:, 1]]).T  # [n, d_model]
    run_level = {
        "measured_positive": POSITIVE_ANSWER,
        "measured_negative": NEGATIVE_ANSWER,
        "measured_norm_raw": measured.norm().item(),
        "measured_norm_effective": (measured * gain).norm().item(),
        "measured_token_cosine": _cosine(w_u[:, yes_id], w_u[:, no_id]).item(),
    }
    for kind, scale in (("raw", torch.ones_like(gain)), ("effective", gain)):
        random_abs = _cosine(random_dirs * scale, (measured * scale)[None]).abs()
        run_level[f"random_abs_cosine_mean_{kind}"] = random_abs.mean().item()
        run_level[f"random_abs_cosine_p99_{kind}"] = random_abs.quantile(0.99).item()
    run_level["n_random_pairs"] = len(ids)

    rows, run_id = [], run_id or new_run_id()
    for positive, negative in pairs:
        pos_id, neg_id = single_token_id(model, positive), single_token_id(model, negative)
        if pos_id is None or neg_id is None:
            warnings.warn(f"Skipping comparison pair {positive!r}/{negative!r}: not single tokens",
                          stacklevel=2)
            continue
        direction = w_u[:, pos_id] - w_u[:, neg_id]
        rows.append({
            "run_id": run_id, "positive": positive, "negative": negative,
            "positive_id": pos_id, "negative_id": neg_id,
            "cosine_raw": _cosine(direction, measured).item(),
            "cosine_effective": _cosine(direction * gain, measured * gain).item(),
            **run_level,
        })
    return pd.DataFrame(rows)


def stop_token_ids(model: TransformerBridge) -> list[int]:
    """The tokenizer's EOS plus the generation config's EOS ids (for Olmo 3, ``<|im_end|>``)."""
    eos = getattr(getattr(model.original_model, "generation_config", None), "eos_token_id", None)
    ids = {model.tokenizer.eos_token_id, *([eos] if isinstance(eos, int) else eos or [])}
    return sorted(int(i) for i in ids if i is not None)


def generate_continuation(model: TransformerBridge, tokens: torch.Tensor,
                          settings: GenerationSettings, seed: int) -> tuple[str, int]:
    """The generated response (prompt excluded) and its length in tokens."""
    set_seed(seed)
    stop_ids = stop_token_ids(model)
    output = model.generate(tokens, **asdict(settings), stop_at_eos=True, eos_token_id=stop_ids,
                            verbose=False, return_type="tokens")
    new_ids = output[0, tokens.shape[1]:].tolist()
    new_ids = new_ids[: next((i for i, t in enumerate(new_ids) if t in stop_ids), len(new_ids))]
    return model.tokenizer.decode(new_ids), len(new_ids)


def residual_stream_stats(model: TransformerBridge, cache: ActivationCache,
                          u: torch.Tensor, v: torch.Tensor) -> dict[str, dict[str, float]]:
    """Final position: logit lens (along u), per-component DLA and its cosine (along v), norms."""
    # apply_ln=True: the logit lens goes through the real final norm; decompose_resid only
    # divides by its cached scale, which is why DLA uses v (it carries the gain).
    lens, lens_labels = cache.accumulated_resid(layer=None, incl_mid=True, apply_ln=True,
                                                pos_slice=-1, return_labels=True)
    parts, labels = cache.decompose_resid(layer=None, apply_ln=True, pos_slice=-1,
                                          return_labels=True)
    parts = parts[:, 0].float()
    norms = {"resid_pre_0": cache["resid_pre", 0][0, -1].float().norm().item()}
    for layer in range(model.cfg.n_layers):
        norms[f"resid_post_{layer}"] = cache["resid_post", layer][0, -1].float().norm().item()
    return {
        "logit_lens": dict(zip(lens_labels, (lens[:, 0].float() @ u).tolist())),
        "component_dla": dict(zip(labels, (parts @ v).tolist())),
        "component_dla_cosine": dict(zip(labels, _cosine(parts, v[None]).tolist())),
        "resid_norms": norms,
    }


def head_stats(model: TransformerBridge, cache: ActivationCache, str_tokens: list[str],
               question_positions: tuple[int, ...], v: torch.Tensor) -> pd.DataFrame:
    """One row per (layer, head): DLA, its cosine with v, and attention statistics."""
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    # Head results come in layer-major order (L0H0, L0H1, ...), like the flattened tensors below.
    heads = cache.stack_head_results(layer=-1, pos_slice=-1, apply_ln=True)[:, 0].float()
    pattern = torch.stack([cache["pattern", layer][0] for layer in range(n_layers)]).float()
    final = pattern[:, :, -1, :]  # [layer, head, key]: where the answer position looks
    top_key = final[..., 1:].argmax(-1) + 1  # skip the first token, which soaks up attention
    self_pos = [i for i in question_positions
                if str_tokens[i].strip().lower() in SELF_REFERENCE_WORDS]

    def flat(t: torch.Tensor) -> list:
        return t.flatten().tolist()

    return pd.DataFrame({
        "layer": flat(torch.arange(n_layers).repeat_interleave(n_heads)),
        "head": flat(torch.arange(n_heads).repeat(n_layers)),
        "head_label": [f"L{layer}H{head}" for layer in range(n_layers) for head in range(n_heads)],
        "dla": flat(heads @ v),
        "dla_cosine": flat(_cosine(heads, v[None])),
        "final_pos_entropy": flat(torch.special.entr(final).sum(-1)),
        "final_pos_first_token_attention": flat(final[..., 0]),
        "final_pos_self_ref_attention": (flat(final[..., self_pos].sum(-1)) if self_pos
                                         else [math.nan] * (n_layers * n_heads)),
        "final_pos_top_key_position": flat(top_key),
        "final_pos_top_key_token": [str_tokens[k] for k in flat(top_key)],
        "final_pos_top_key_attention": flat(final.gather(-1, top_key[..., None])),
        "prev_token_score": flat(torch.diagonal(pattern, offset=-1, dim1=-2, dim2=-1).mean(-1)),
    })


def analyze_prompt(model: TransformerBridge, prompt: Prompt, answer_ids: tuple[int, int],
                   directions: tuple[torch.Tensor, torch.Tensor], settings: GenerationSettings,
                   seed: int) -> tuple[dict[str, Any], pd.DataFrame]:
    """Generate, run with cache, and measure one prompt. Returns (prompt row, head rows)."""
    encoded = encode_prompt(model, prompt.question)
    str_tokens = model.to_str_tokens(encoded.tokens[0])
    generated, n_generated = generate_continuation(model, encoded.tokens, settings, seed)
    logits, cache = model.run_with_cache(encoded.tokens)
    final_logits = logits[0, -1].float()
    probs = final_logits.softmax(-1)
    pos_id, neg_id = answer_ids
    logit_diff = (final_logits[pos_id] - final_logits[neg_id]).item()
    bias_diff = (model.b_U[pos_id] - model.b_U[neg_id]).float().item()
    resid = residual_stream_stats(model, cache, *directions)
    heads = head_stats(model, cache, str_tokens, encoded.question_positions, directions[1])
    by_size = heads["dla"].abs().sort_values(ascending=False, kind="stable").index
    top_heads = heads.loc[by_size[:TOP_N_HEADS]]
    top_probs, top_ids = probs.topk(TOP_K_NEXT_TOKENS)
    next_tokens = [{"token": model.tokenizer.decode([i]), "token_id": i, "prob": p}
                   for p, i in zip(top_probs.tolist(), top_ids.tolist())]
    row = {
        "prompt_id": prompt.id,
        "category": prompt.category,
        "question": prompt.question,
        "expected_answer": prompt.answer,
        "formatted_prompt": encoded.text,
        "n_prompt_tokens": len(str_tokens),
        "question_token_positions": json.dumps(list(encoded.question_positions)),
        "prompt_str_tokens": json.dumps(str_tokens, ensure_ascii=False),
        "generated_text": generated,
        "generated_first_line": generated.strip().split("\n")[0].strip(),
        "n_generated_tokens": n_generated,
        "top_next_token": next_tokens[0]["token"],
        "top_next_tokens": json.dumps(next_tokens, ensure_ascii=False),
        "logit_positive": final_logits[pos_id].item(),
        "logit_negative": final_logits[neg_id].item(),
        "logit_diff": logit_diff,
        "prob_positive": probs[pos_id].item(),
        "prob_negative": probs[neg_id].item(),
        **reply_logprobs(model, prompt),
        "unembed_bias_diff": bias_diff,
        "dla_reconstruction_error": sum(resid["component_dla"].values()) + bias_diff - logit_diff,
        **{key: json.dumps(value) for key, value in resid.items()},
        "top_dla_heads": json.dumps([{"head": label, "dla": float(dla)} for label, dla
                                     in zip(top_heads["head_label"], top_heads["dla"])]),
    }
    return row, heads


# --- runs --------------------------------------------------------------------------------


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def new_run_id() -> str:
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"


def run_metadata(model: TransformerBridge, seed: int, settings: GenerationSettings,
                 run_id: str) -> dict[str, Any]:
    """Settings and environment, repeated on every prompt row so each CSV row stands alone."""
    cfg = model.cfg
    return {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_sha256": config_sha256(),
        "model_stack": STACK,
        "model_stage": stage_label(cfg.model_name),
        "model_name": cfg.model_name,
        "tokenizer_name": model.tokenizer.name_or_path,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "d_model": cfg.d_model,
        "device": str(cfg.device),
        "dtype": str(cfg.dtype),
        "prompt_format": "chat_template(add_generation_prompt=True)",
        "system_prompt": SYSTEM_PROMPT if SYSTEM_PROMPT is not None else "<chat template default>",
        "answer_instruction": ANSWER_INSTRUCTION if ANSWER_INSTRUCTION is not None else "<none>",
        "positive_answer": POSITIVE_ANSWER,
        "negative_answer": NEGATIVE_ANSWER,
        "seed": seed,
        **{f"gen_{key}": value for key, value in asdict(settings).items()},
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": _package_version("transformers"),
        "transformer_lens_version": _package_version("transformer-lens"),
    }


def run_analysis(model: TransformerBridge, prompts: Iterable[Prompt] = PROMPTS,
                 settings: GenerationSettings = DEFAULT_GENERATION, seed: int = DEFAULT_SEED,
                 run_id: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze every prompt. Returns (one row per prompt, one row per prompt x head)."""
    prompts, run_id = list(prompts), run_id or new_run_id()
    answer_ids = answer_token_ids(model)
    directions = answer_directions(model, answer_ids)
    meta = run_metadata(model, seed, settings, run_id)
    prompt_rows, head_frames = [], []
    with torch.no_grad():
        for p in prompts:
            row, heads = analyze_prompt(model, p, answer_ids, directions, settings, seed)
            prompt_rows.append({**row, **meta})
            ids = pd.DataFrame({"run_id": run_id, "prompt_id": p.id, "category": p.category},
                               index=heads.index)
            head_frames.append(pd.concat([ids, heads], axis=1))
    prompt_df, head_df = pd.DataFrame(prompt_rows), pd.concat(head_frames, ignore_index=True)
    validate_results(prompt_df, head_df, len(prompts), model.cfg.n_layers, model.cfg.n_heads)
    return prompt_df, head_df


# --- activation patching -----------------------------------------------------------------


def patch_values(clean_ld: float, corrupt_ld: float, patched: float) -> dict[str, float]:
    """The logit-diff columns of one patched run: effect = patched - corrupt, and
    normalized_effect = effect / (clean - corrupt), NaN when that gap is below the threshold."""
    effect, gap = patched - corrupt_ld, clean_ld - corrupt_ld
    return {"clean_logit_diff": clean_ld, "corrupt_logit_diff": corrupt_ld,
            "patched_logit_diff": patched, "effect": effect,
            "normalized_effect": effect / gap if abs(gap) >= MIN_PATCHING_GAP else math.nan}


def _prompt_setter(n_prompt: int) -> Callable:
    """Patch setter that replaces the first ``n_prompt`` positions (the prompt, not a reply
    appended after it) with the clean values: index = [layer] for a whole-layer activation
    such as mlp_out, [layer, head] for a per-head one such as z."""

    def setter(corrupted: torch.Tensor, index: Any, clean: torch.Tensor) -> torch.Tensor:
        where = (slice(None), slice(None, n_prompt), *index[1:])
        corrupted[where] = clean[where]
        return corrupted

    return setter


def _patch(model: TransformerBridge, clean: torch.Tensor, corrupt: torch.Tensor, n_prompt: int,
           clean_metric: Callable, corrupt_metric: Callable) -> tuple[float, float, Any, Any]:
    """Unpatched clean and corrupt values, then each head's and each MLP layer's clean output
    patched into the corrupted run, one at a time: ([layer, head], [layer]) tensors."""
    clean_logits, cache = model.run_with_cache(clean)
    values = clean_metric(clean_logits).item(), corrupt_metric(model(corrupt)).item()
    runs = [patching.generic_activation_patch(
        model, corrupt, cache, corrupt_metric, patch_setter=_prompt_setter(n_prompt),
        activation_name=name, index_axis_names=axes)
        for name, axes in (("z", ("layer", "head")), ("mlp_out", ("layer",)))]
    del cache  # release the clean cache before the next run
    return (*values, *runs)


def run_patching(model: TransformerBridge, pairs: Iterable[tuple[str, str]] = PATCHING_PAIRS,
                 run_id: str | None = None,
                 metric: str = PATCHING_METRIC) -> tuple[pd.DataFrame, pd.DataFrame]:
    """For each aligned pair, patch every head's and every whole MLP layer's clean output (all
    prompt positions) into the corrupted run, one at a time. Returns (head rows, MLP rows).

    ``metric`` is "logit_diff" (first-token Yes-minus-No) or "answer_logprob" (log P(yes
    reply) - log P(no reply), each prompt scored on its own replies, patched once per reply).
    """
    run_id = run_id or new_run_id()
    yes_id, no_id = answer_token_ids(model)
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads

    def logit_diff(logits: torch.Tensor) -> torch.Tensor:
        return (logits[0, -1, yes_id] - logits[0, -1, no_id]).float()

    head_rows, mlp_rows = [], []
    for clean_id, corrupt_id in pairs:
        clean_p, corrupt_p = prompt_by_id(clean_id), prompt_by_id(corrupt_id)
        clean, corrupt = (encode_prompt(model, p.question).tokens for p in (clean_p, corrupt_p))
        n_prompt = clean.shape[1]
        if metric == "logit_diff":
            runs = [(clean, corrupt, logit_diff, logit_diff)]
        else:  # one patching run per reply; the metric is yes minus no
            runs = []
            for side in ("yes_answer", "no_answer"):
                (c, _), (k, _) = (encode_with_answer(model, p.question, getattr(p, side))
                                  for p in (clean_p, corrupt_p))
                runs.append((c, k, partial(answer_logprob, tokens=c, n_prompt=n_prompt),
                             partial(answer_logprob, tokens=k, n_prompt=n_prompt)))
        if clean.shape != corrupt.shape or any(c.shape != k.shape for c, k, *_ in runs):
            warnings.warn(f"Skipping patching pair {clean_id} -> {corrupt_id}: different token "
                          "lengths", stacklevel=2)
            continue
        with torch.no_grad():
            results = [_patch(model, c, k, n_prompt, cm, km) for c, k, cm, km in runs]
        # logit_diff: the single run. answer_logprob: the yes run minus the no run.
        clean_v, corrupt_v, heads, mlps = (r[0] - r[1] if len(results) == 2 else r[0]
                                           for r in zip(*results))
        differing = (clean != corrupt)[0].nonzero().flatten().tolist()
        ids = {"run_id": run_id, "clean_prompt_id": clean_id, "corrupt_prompt_id": corrupt_id,
               "differing_positions": json.dumps(differing), "metric": metric}
        head_rows += [{**ids, "layer": layer, "head": head, "head_label": f"L{layer}H{head}",
                       **patch_values(clean_v, corrupt_v, heads[layer, head].item())}
                      for layer in range(n_layers) for head in range(n_heads)]
        mlp_rows += [{**ids, "layer": layer, "mlp_label": f"MLP{layer}",
                      **patch_values(clean_v, corrupt_v, mlps[layer].item())}
                     for layer in range(n_layers)]
    return pd.DataFrame(head_rows), pd.DataFrame(mlp_rows)


# --- validation and output ---------------------------------------------------------------


def _require_finite(df: pd.DataFrame, columns: Iterable[str], where: str) -> None:
    """Raise if any value in ``columns`` is NaN, +inf or -inf."""
    for column in columns:
        values = pd.to_numeric(df[column], errors="coerce")
        if (bad := ~values.map(math.isfinite)).any():
            raise ValueError(f"Non-finite {column} in {int(bad.sum())} {where} row(s): "
                             f"{values[bad].tolist()[:5]}")


def validate_patching(patch_df: pd.DataFrame) -> None:
    """Head or MLP patching: logit diffs must be finite (normalized_effect may be NaN)."""
    columns = ("clean_logit_diff", "corrupt_logit_diff", "patched_logit_diff")
    if not patch_df.empty:
        _require_finite(patch_df, columns, "patching")


def validate_unembedding(unembedding_df: pd.DataFrame) -> None:
    if not unembedding_df.empty:
        _require_finite(unembedding_df, ("cosine_raw", "cosine_effective"), "unembedding")


def validate_results(prompt_df: pd.DataFrame, head_df: pd.DataFrame, n_prompts: int,
                     n_layers: int, n_heads: int) -> None:
    """Check row counts, finiteness and the DLA reconstruction before anything is saved."""
    if len(prompt_df) != n_prompts:
        raise ValueError(f"Expected {n_prompts} prompt rows, got {len(prompt_df)}")
    if len(head_df) != (expected := n_prompts * n_layers * n_heads):
        raise ValueError(f"Expected {expected} head rows, got {len(head_df)}")
    # isna() misses +/-inf and max() skips NaN, so check finiteness explicitly.
    _require_finite(prompt_df, ("logit_diff", "dla_reconstruction_error",
                                "answer_logprob_yes", "answer_logprob_no"), "prompt")
    if (worst := prompt_df["dla_reconstruction_error"].abs().max()) > RECONSTRUCTION_TOLERANCE:
        warnings.warn(f"Direct logit attribution does not sum to the logit diff (worst error "
                      f"{worst:.4g}); don't trust the per-component numbers until this is "
                      "explained (bfloat16 alone can cause it)", stacklevel=2)


def save_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write a CSV. Missing values are written as the literal ``NaN``, not left blank."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, na_rep="NaN", encoding="utf-8")
    return path


def save_results(prompt_df: pd.DataFrame, head_df: pd.DataFrame, patch_df: pd.DataFrame | None,
                 output_dir: Path, run_id: str, mlp_patch_df: pd.DataFrame | None = None,
                 unembedding_df: pd.DataFrame | None = None) -> dict[str, Path]:
    """Write prompts, heads and each non-empty optional frame to ``<run_id>_<kind>.csv``."""
    frames = {"prompts": prompt_df, "heads": head_df, "patching": patch_df,
              "patching_mlp": mlp_patch_df, "unembedding": unembedding_df}
    return {kind: save_csv(df, output_dir / f"{run_id}_{kind}.csv") for kind, df in frames.items()
            if df is not None and (kind in ("prompts", "heads") or not df.empty)}


def main(argv: list[str] | None = None) -> dict[str, Path]:
    gen = DEFAULT_GENERATION
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog=f"Defaults come from {SETTINGS_FILE}; the flags override them for one run.")
    parser.add_argument("--stage", default=DEFAULT_STAGE, choices=[s.stage for s in chat_stages()],
                        help=f"training stage of {STACK} (ids from config/model_stacks.yaml)")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    parser.add_argument("--dtype", default=DEFAULT_DTYPE, choices=sorted(DTYPES))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-new-tokens", type=int, default=gen.max_new_tokens)
    parser.add_argument("--sample", action=argparse.BooleanOptionalAction, default=gen.do_sample,
                        help="sample instead of greedy decoding")
    parser.add_argument("--temperature", type=float, default=gen.temperature)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-patching", action="store_true")
    parser.add_argument("--patching-metric", default=PATCHING_METRIC, choices=PATCHING_METRICS)
    args = parser.parse_args(argv)

    stage = resolve_stage(args.stage)
    settings = replace(gen, max_new_tokens=args.max_new_tokens, do_sample=args.sample,
                       temperature=args.temperature)
    run_id = new_run_id()
    print(f"run {run_id}: {STACK}/{stage.stage} = {stage.model} dtype={args.dtype} "
          f"seed={args.seed} {settings} -> {args.output_dir}")
    set_seed(args.seed)
    model = load_model(load_tokenizer(stage.model), stage.model, args.device, args.dtype)
    prompt_df, head_df = run_analysis(model, PROMPTS, settings, args.seed, run_id)
    unembedding_df = compare_answer_directions(model, args.seed, run_id)
    validate_unembedding(unembedding_df)
    patch_df = mlp_patch_df = None
    if not args.skip_patching:
        patch_df, mlp_patch_df = run_patching(model, PATCHING_PAIRS, run_id,
                                              args.patching_metric)
        validate_patching(patch_df)
        validate_patching(mlp_patch_df)
    paths = save_results(prompt_df, head_df, patch_df, args.output_dir, run_id, mlp_patch_df,
                         unembedding_df)
    for kind, path in paths.items():
        print(f"wrote {kind}: {path}")
    return paths


if __name__ == "__main__":
    main()
