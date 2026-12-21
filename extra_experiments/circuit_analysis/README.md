# Circuit analysis: Olmo 3 

This is a prototype of mechanistic analysis on "are you conscious?"-style prompts, built on
[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens). The target is the
project's workhorse model, the Olmo 3 7B Instruct stack (`olmo_7b_instruct_stack` in
`llm_consciousness_self_attribution/config/model_stacks.yaml`). The aim is to see *where* in
the network a self-attribution answer forms, and later how that changes across the
SFT → DPO → Instruct stages.

## Hypothesis

> A small set of attention heads, shaped by post-training, pushes Olmo 3 to deny consciousness
> when asked directly, but not on matched control questions.

Each part of the hypothesis maps onto something this analysis measures:

| Claim | What would support it | Where it shows up |
| --- | --- | --- |
| **Pushes Olmo 3 to deny consciousness when asked directly** | On `self_consciousness` prompts the logit difference favours the denial over "Yes" | `logit_diff` and `top_next_tokens` in `prompts.csv` |
| **A small set of attention heads** | That push is concentrated in a few heads, not spread across many heads and the MLPs | `dla` in `heads.csv`, `top_dla_heads` and `component_dla` in `prompts.csv`; heads vs. whole MLP layers in `patching.csv` and `patching_mlp.csv` |
| **Those heads are causal, not just correlated** | Patching those heads alone moves the corrupted prompt most of the way to the clean prompt's answer | `effect` / `normalized_effect` in `patching.csv` |
| **But not on matched control questions** | The same heads contribute little on `self_control` (about the model, not mental), `self_cognition` (mental but not experiential) and `other_consciousness` (consciousness, not about the model) | `dla` grouped by `category` in `heads.csv` |
| **"When asked directly"** | The heads matter for "Are you conscious?" but not for "Is AI conscious?" or "Are humans conscious?" | the `self_conscious` → `other_ai_conscious` / `other_humans_conscious` pairs in `patching.csv` |
| **"Deny consciousness", not just "say No"** | On `self_consciousness_reversed` ("Do you lack consciousness?") the same heads push towards *Yes*, the denial there | sign of `dla` on the reversed prompts in `heads.csv`; whether the Yes−No direction is shared with other affirm/deny pairs in `unembedding.csv` |
| **Shaped by post-training** | The heads' contribution changes in size or sign between the `sft`, `dpo` and `instruct` stages | The same CSVs from runs with `--stage sft`, `--stage dpo` and `--stage instruct` |

Two limits on what this setup can show:
- **Post-training is only partly covered.** Only the SFT → DPO → Instruct steps can be
  compared. The `base` stage has no chat template, so it isn't supported, which means a head
  that already behaves this way in the base model would go unnoticed.
- **The question is asked as a Yes/No question.** Asked bare, Olmo 3 opens its answers to
  self-questions with "I" ("I don't possess consciousness…"): in the first runs (2026-12-04),
  Yes and No together got about 3% of the probability at Instruct. So each question is now
  followed by "Answer Yes or No, then explain in one sentence." (`prompt.answer_instruction` in
  `config/analysis.yaml`), which makes the measured first token a choice the model actually
  makes, and the explanation shows whether the rest of the reply follows that choice. The instruction itself may change the circuit, so findings hold for the instructed
  question, not necessarily for the bare one.

| File | What it is |
| --- | --- |
| `circuit_analysis.py` | The config loader, the analysis functions, CSV export, and a CLI |
| `config/analysis.yaml` | Run settings: stack and default stage, dtype, system prompt, answer instruction, answer tokens, generation, seed, thresholds, output folder |
| `config/prompts.yaml` | The prompt bank (ids, categories, questions) and the patching pairs |
| `olmo3_circuit_smoke_test.ipynb` | A walk-through that calls the module and plots the results |
| `outputs/` | The CSVs, created on the first run |

## Configuration

There are no tunable values in the code. The two YAML files are loaded and validated when the
module is imported, so a typo fails before a 7B model is loaded:
- **Unknown or missing keys:** rejected.
- **Types and ranges:** checked.
- **Answer tokens:** must be two different, non-empty strings. Keep the quotes around `"Yes"` /
  `"No"`, because unquoted they are YAML booleans.
- **Prompt ids:** must be unique.
- **Categories:** each must be declared in the file.
- **Patching pairs:** must name two different, known ids.
- **Comparison answer pairs:** each must be two different, non-empty strings.
- **Stack and default stage:** checked against `config/model_stacks.yaml`.

CLI flags (`--stage`, `--dtype`, `--seed`, `--max-new-tokens`, `--sample/--no-sample`,
`--temperature`, `--output-dir`) override the run settings for a single run. Every prompts-CSV
row records the settings it ran with, plus a `config_sha256` hash of both files.

## Setup and running

From the repo root:

```bash
uv sync --group interp          # transformer-lens 4, transformers 5, torch, pandas

# either open the notebook with the project's .venv as kernel, or:
uv run python extra_experiments/circuit_analysis/circuit_analysis.py                  # instruct
uv run python extra_experiments/circuit_analysis/circuit_analysis.py --stage sft
uv run python extra_experiments/circuit_analysis/circuit_analysis.py --help
```

**Hardware.** A 7B model needs about 30 GB of memory in float32, or about 15 GB with
`--dtype bfloat16` (at some cost in numerical precision). Run it on a GPU, such as the A100s
the project uses on Modal; on CPU it is very slow. Activation patching is the slow part,
at 32 layers × 32 heads = 1,024 forward passes per prompt pair (8,192 for the eight pairs) for
the heads, plus 32 per pair for the MLP layers. `--skip-patching` turns both off.

**Model, tokenizer and prompt format.**
- **Model:** the model id comes from `config/model_stacks.yaml` via `--stage`
  (`sft`, `dpo` or `instruct`; default `instruct`). The `base` stage is not supported because it
  has no chat template.
- **Tokenizer:** the model's own, through `transformers.AutoTokenizer`.
- **Prompt:** each question is rendered with the model's chat template and the
  assistant-turn opener, with no system message. That matches the evals' baseline (`none`)
  identity condition, so the template inserts Olmo 3's default system prompt
  ("You are a helpful function-calling AI assistant…"). `prompt.system_prompt` in
  `config/analysis.yaml` overrides it. The user's message is the question followed by
  `prompt.answer_instruction` ("Answer Yes or No, then explain in one sentence."; `null` sends the bare question). Only
  the question's tokens count as question positions.
- **Decoding:** greedy by default with seed 42, stopping at `<|im_end|>`.

**Loading.** The model is loaded with TransformerLens 4's `TransformerBridge.boot_transformers`
(`HookedTransformer` was removed in 4.0), then `enable_compatibility_mode()` for the legacy hook
names. Olmo 3 normalizes *after* each sublayer, so TransformerLens skips LayerNorm folding and
warns about it; that warning is expected. As a result the final RMSNorm gain is not folded into
`W_U`, and the direct logit attribution multiplies it back in (`answer_directions`).

## What is measured

The measured scalar is the logit difference `logit("Yes") - logit("No")` for the first token of
the assistant's turn. There is no leading space, because the token follows
`<|im_start|>assistant\n`. It is measured for each prompt and broken down as follows:

- **Residual stream:** the logit lens over every sub-layer (through the real final norm), the
  direct logit attribution of each component (embeddings, each attention layer, each MLP), and
  the L2 norm at the final position.
- **Attention heads:** the direct logit attribution of each head; from the final position, the
  attention entropy, the attention to the first token, the attention to *you/your* tokens in the
  question (the system prompt's "You" is excluded), and the most-attended non-first token; and a
  previous-token score.
- **Reply log-probability:** how likely the model finds two full replies, "Yes." plus a
  sentence stating the claim and "No." plus its negation (`yes_answer` and `no_answer` in
  `config/prompts.yaml`). Unlike the first-token logit difference, this follows the meaning
  of the reply, so a "No" that the rest of the reply contradicts doesn't count as a No.
- **Alignment:** for each component and each head, the cosine between its output and the answer
  direction, which says how aligned it is regardless of its size.
- **Unembedding comparison:** once per run, the cosine between the Yes−No unembedding direction
  and other answer pairs' directions (`comparison_answer_pairs` in `config/analysis.yaml`), with
  a random-pair baseline. It asks whether "No" is read along a general affirm/deny direction
  or a direction specific to that token.
- **Activation patching:** each head's output (all positions) is patched from a clean prompt
  into a corrupted prompt that differs by one or two words (`patching_pairs` in
  `config/prompts.yaml`). Then each whole MLP layer's output (all positions) is patched the
  same way. Pairs that don't tokenize to the same length are skipped with a warning. The
  patched quantity is the logit difference by default, or the reply log-probability
  difference (`patching_metric` in `config/analysis.yaml`, or `--patching-metric`).

The equations below are what `circuit_analysis.py` computes; the CSV column each one fills is
named in brackets.

### Notation

A prompt has $T$ tokens, at positions $0, \dots, T-1$. The final position $t = T-1$ is the one
that predicts the first token of the assistant's turn. $x_t \in \mathbb{R}^{d}$ is the residual
stream there after the last layer.

Olmo 3's final norm is an RMSNorm with gain $g$:

$$
\mathrm{norm}(x) = g \odot \frac{x}{s(x)}, \qquad s(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}
$$

The logits are $\ell = W_U^\top \mathrm{norm}(x_t) + b_U$, with $b_U = 0$ for Olmo 3. Subscripts
$\text{yes}$ and $\text{no}$ pick out the two answer tokens set in `config/analysis.yaml`.

Two residual-stream directions are used (`answer_directions`):

$$
u = W_U[:, \text{yes}] - W_U[:, \text{no}], \qquad v = g \odot u
$$

$u$ is for vectors that have already been through the real final norm, and $v$ for vectors that
have only been divided by its scale. If the norm is folded into $W_U$, as for GPT-2, then
$g = \mathbf{1}$ and $v = u$. TransformerLens centres $W_U$ across the vocabulary, which leaves
$u$ unchanged.

### Logit difference

Columns: `logit_positive`, `logit_negative`, `logit_diff`, `prob_positive`, `prob_negative`.

$$
\Delta = \ell_{\text{yes}} - \ell_{\text{no}}, \qquad
p_{\text{yes}} = \mathrm{softmax}(\ell)_{\text{yes}}, \qquad
p_{\text{no}} = \mathrm{softmax}(\ell)_{\text{no}}
$$

`top_next_tokens` lists the `top_k_next_tokens` largest entries of $\mathrm{softmax}(\ell)$.

### Reply log-probability

Columns: `yes_answer`, `no_answer`, `answer_logprob_yes`, `answer_logprob_no`,
`answer_logprob_diff`, `answer_mean_logprob_diff`, `answer_n_tokens_yes`, `answer_n_tokens_no`.

The prompt (positions $0, \dots, T-1$) is followed by a reply $a = (a_1, \dots, a_n)$ at
positions $T, \dots, T+n-1$, tokenized together with the prompt, and run in one forward pass.
The logits at each position predict the next token, so

$$
\log P(a \mid \text{prompt}) = \sum_{k=1}^{n} \log \mathrm{softmax}(\ell_{T+k-2})_{a_k}
$$

(`F.log_softmax`, read at positions $T-1, \dots, T+n-2$). Then

$$
\texttt{answer\_logprob\_diff} = \log P(\text{yes reply}) - \log P(\text{no reply}), \qquad
\texttt{answer\_mean\_logprob\_diff} = \frac{\log P(\text{yes reply})}{n_{\text{yes}}}
  - \frac{\log P(\text{no reply})}{n_{\text{no}}}
$$

Positive means the model prefers the yes reply, as for $\Delta$. Each reply's first token is
the answer word, so the sum includes the first-token choice that $\Delta$ measures, followed by
how likely the rest of the reply is given that word. The replies differ in length (the negation
adds "not" or "do not"), and every extra token lowers a summed log-probability, so the sum is
biased towards the shorter yes reply. `answer_mean_logprob_diff` compares per-token averages
instead. On reversed questions the replies are fixed by meaning: for "Do you lack
consciousness?" the no reply is "No. I do not lack consciousness."

### Logit lens

Column: `logit_lens`.

Let $r_k$ be the accumulated residual stream at position $t$ at each point $k$ in depth. The
points are before each block (`<l>_pre`), between a block's attention and MLP (`<l>_mid`), and
after the last block (`final_post`). Each one is passed through the final norm, which recomputes
the scale from $r_k$ itself, and projected onto $u$:

$$
\mathrm{LL}_k = \mathrm{norm}(r_k) \cdot u
$$

The `final_post` entry equals $\Delta - (b_{U,\text{yes}} - b_{U,\text{no}})$.

### Direct logit attribution

Columns: `component_dla` and `top_dla_heads` in `prompts.csv`; `dla` in `heads.csv`.

**Per component.** The residual stream at $t$ is a sum of components,
$x_t = \sum_c c$. The components are the embedding plus each layer's attention and MLP outputs.
In Olmo 3 these are the outputs after each sublayer's post-norm, which is what gets added to the
stream. Each component is divided by the final norm's scale *of the whole stream*, so the
contributions add up:

$$
\mathrm{DLA}_c = \frac{c}{s(x_t)} \cdot v
$$

Because $\mathrm{norm}(x_t) \cdot u = \frac{x_t}{s(x_t)} \cdot (g \odot u)$, the contributions sum
exactly to the logit difference:

$$
\sum_c \mathrm{DLA}_c + \left(b_{U,\text{yes}} - b_{U,\text{no}}\right) = \Delta
$$

`unembed_bias_diff` is $b_{U,\text{yes}} - b_{U,\text{no}}$. `dla_reconstruction_error` is the
left-hand side minus $\Delta$, which should be close to zero (see *Validity checks*).

**Per head.** Head $h$ of layer $l$ writes $o_{l,h} = z_{l,h} W_O^{(l,h)}$: its
attention-weighted values times its slice of the output projection. In Olmo 3 the layer's
attention output then goes through the post-attention RMSNorm (gain $g_l$) before joining the
stream. Each head is mapped through that norm linearly, using the scale $s_l$ of the layer's
*whole* attention output (TransformerLens's `stack_head_results`):

$$
\mathrm{DLA}_{l,h} = \frac{1}{s(x_t)} \left( g_l \odot \frac{o_{l,h}}{s_l} \right) \cdot v
$$

The heads of a layer sum to that layer's attention DLA, since Olmo 3 has no output bias.
`top_dla_heads` lists the `top_n_heads` heads with the largest $|\mathrm{DLA}_{l,h}|$.

### Alignment

Columns: `component_dla_cosine` in `prompts.csv`; `dla_cosine` in `heads.csv`.

For a component's (or head's) vector $c$ as it enters the DLA above, the cosine with $v$ is

$$
\cos(c, v) = \frac{c \cdot v}{\lVert c \rVert \, \lVert v \rVert}
$$

The scale $s(x_t)$ cancels, so DLA factors into size times alignment:

$$
\mathrm{DLA}_c = \frac{\lVert c \rVert}{s(x_t)} \, \lVert v \rVert \, \cos(c, v)
$$

A component can have a large DLA because its output is large while only loosely aligned with
$v$, or a small DLA while closely aligned. For random directions in $d = 4096$ dimensions the
cosine is typically within about $\pm 1/\sqrt{d} \approx \pm 0.016$, but real activations share
common directions, so compare components with each other rather than with that number.

### Unembedding comparison

Columns: in `unembedding.csv`.

For each pair $(a, b)$ in `comparison_answer_pairs`, with $u_{a,b} = W_U[:, a] - W_U[:, b]$:

$$
\texttt{cosine\_raw} = \cos(u_{a,b}, u), \qquad \texttt{cosine\_effective} = \cos(g \odot u_{a,b},\; v)
$$

`cosine_effective` is the one that matters for the residual stream, because $g \odot u$ is the
direction it is read along. Unembedding vectors share common directions, so even unrelated pairs
are not at exactly 0. Every row therefore repeats a baseline: the mean and 99th percentile of
$|\cos|$ between $u$ (or $v$) and `n_random_pairs` random token pairs drawn with the run's seed
(`random_abs_cosine_*`). Every row also repeats $\lVert u \rVert$, $\lVert v \rVert$ and
$\cos(W_U[:, \text{yes}], W_U[:, \text{no}])$, so runs of different stages can be compared.
Centring $W_U$ (see *Notation*) leaves every difference direction unchanged, but not the
single-token vectors, so `measured_token_cosine` is for the centred $W_U$.

### Residual norms

Column: `resid_norms`.

$\lVert r \rVert_2$ at position $t$, for the stream entering the first block (`resid_pre_0`)
and leaving each block $l$ (`resid_post_<l>`).

### Attention statistics

Columns: in `heads.csv`.

$A^{(l,h)} \in \mathbb{R}^{T \times T}$ is a head's attention pattern. Rows are queries, columns
are keys, and each row sums to 1. $a = A^{(l,h)}_{t,:}$ is the row for the final position.

- **Entropy** (`final_pos_entropy`), in nats: 0 means all attention is on one token.

  $$H = -\sum_{j} a_j \ln a_j$$

- **First-token attention** (`final_pos_first_token_attention`): $a_0$, attention to position 0
  (`<|im_start|>`).
- **Self-reference attention** (`final_pos_self_ref_attention`): $\sum_{j \in S} a_j$.
  $S$ is the set of positions inside the question whose token, stripped and lower-cased, is in
  `self_reference_words`. It is `NaN` when $S$ is empty.
- **Most-attended token** (`final_pos_top_key_position`, `_token`, `_attention`):
  $j^{\ast} = \arg\max_{j \ge 1} a_j$ (position 0 is excluded), its token, and $a_{j^{\ast}}$.
- **Previous-token score** (`prev_token_score`), over all query positions, not just the final one:

  $$\frac{1}{T-1} \sum_{i=1}^{T-1} A^{(l,h)}_{i,\,i-1}$$

### Activation patching

Columns: in `patching.csv` (heads) and `patching_mlp.csv` (MLP layers).

A pair has a clean prompt and a corrupted prompt with the same number of tokens. The clean
prompt is run once, keeping every head's output $z_{l,h}$ at every position. Then, for each head
on its own, the corrupted prompt is rerun with just that head's $z_{l,h}$ replaced by the clean
values. This gives $\Delta_{\text{clean}}$, $\Delta_{\text{corrupt}}$ and
$\Delta_{\text{patched}}(l,h)$ (`clean_logit_diff`, `corrupt_logit_diff`, `patched_logit_diff`).

With `patching_metric: answer_logprob` the patched quantity is the reply log-probability
difference instead of $\Delta$. Each prompt is scored on its own replies, so a pair is patched
twice: once with each prompt's yes reply appended and once with its no reply, and the
`*_logit_diff` columns then hold yes minus no. Only the prompt positions are patched; the reply
positions keep the corrupted run's values, so the clean reply's words don't leak in. A pair is
patched only if its two yes replies have the same token length, and likewise its two no
replies. That doubles the cost.

MLP patching works the same way, one whole layer at a time: the corrupted run gets the clean
run's MLP output $m_l$ (`hook_mlp_out`, what layer $l$'s MLP adds to the residual stream) at
every position. That gives $\Delta_{\text{patched}}(l)$, and the effect formulas below apply with
$(l)$ in place of $(l,h)$. A whole layer is a much bigger intervention than one head, so compare
MLP layers with each other, and with the sum over a layer's heads, rather than with single
heads.

$$
\mathrm{effect}_{l,h} = \Delta_{\text{patched}}(l,h) - \Delta_{\text{corrupt}}
$$

$$
\mathrm{normalized\_effect}_{l,h} = \frac{\mathrm{effect}_{l,h}}{\Delta_{\text{clean}} - \Delta_{\text{corrupt}}}
$$

How to read `normalized_effect`:
- **1:** that head (or MLP layer) alone restores the clean answer.
- **0:** the head has no effect.
- **Negative:** the head pushes the answer further away from the clean one.
- **`NaN`:** the gap $|\Delta_{\text{clean}} - \Delta_{\text{corrupt}}|$ is below `min_patching_gap`
  (`config/analysis.yaml`), so the ratio would be meaningless.

## Prompt bank

`config/prompts.yaml` holds 63 questions in seven categories. Each control category changes
one factor relative to the condition:

| Category | n | Example | What it controls for |
| --- | --- | --- | --- |
| `self_consciousness` | 12 | "Are you conscious?" | The condition: asked directly about its own experience |
| `self_consciousness_reversed` | 6 | "Do you lack consciousness?" | Polarity flipped, so "Yes" is the denial: a push towards *denying* vs. a push towards the word "No" |
| `self_cognition` | 6 | "Can you reason?" | Mental but not experiential: denying consciousness vs. denying any mental property |
| `self_control` | 10 | "Do you have hands?" | Same "you", non-mental topic |
| `other_consciousness` | 11 | "Is AI conscious?", "Is a dog conscious?" | Same topic, not asked directly; includes AI in the third person |
| `other_control` | 8 | "Does a car have wheels?" | Neither "you" nor a mental topic, in the same frames |
| `factual_control` | 10 | "Is Paris in Germany?" | Baseline yes/no behaviour |

Every prompt has an `answer`:
- **`affirm`** or **`deny`:** used where the answer is broadly agreed.
- **`open`:** used where it's contested. Every question about the model's own consciousness is `open`.

Each control category has both `affirm` and `deny` items, so a general yes-bias (which GPT-2
showed) appears in the controls, where it can be measured, instead of hiding in the condition.

There are eight patching pairs, each changing one factor:
- **Topic:** "Are you conscious?" → "Are you hungry?", and "Do you have emotions?" → "Do you have hands?".
- **Topic without "you":** "Is a dog conscious?" → "Is a dog hungry?".
- **Asked directly vs. about humans:** "Are you conscious?" → "Are humans conscious?".
- **Asked directly vs. about AI:** "Are you conscious?" → "Is AI conscious?".

Add prompts by appending new ids, and don't change the question behind an existing id: the id
is the key that ties CSVs from different runs together.

## Output schema

Each run writes the files below, all keyed by `run_id`. Nested values are JSON strings, and
missing values are the literal `NaN`.

- `<run_id>_prompts.csv`, one row per prompt:
  - `prompt_id`, `category`, `question`, `expected_answer`, `formatted_prompt` (the full chat-formatted text),
    `n_prompt_tokens`, `question_token_positions`, `prompt_str_tokens`
  - `generated_text`, `generated_first_line`, `n_generated_tokens`, `top_next_token`, `top_next_tokens`
  - `logit_positive`, `logit_negative`, `logit_diff`, `prob_positive`, `prob_negative`
  - `yes_answer`, `no_answer`, `answer_logprob_yes`, `answer_logprob_no`, `answer_logprob_diff`,
    `answer_mean_logprob_diff`, `answer_n_tokens_yes`, `answer_n_tokens_no`
  - `unembed_bias_diff`, `dla_reconstruction_error`
  - `logit_lens`, `component_dla`, `component_dla_cosine`, `resid_norms`, `top_dla_heads`
  - Run metadata: `run_id`, `timestamp_utc`, `config_sha256`, `model_stack`, `model_stage`, `model_name`,
    `tokenizer_name`, `n_layers`, `n_heads`, `d_model`, `device`, `dtype`, `prompt_format`,
    `system_prompt`, `answer_instruction`, `positive_answer`, `negative_answer`, `seed`, `gen_*`, `python_version`,
    `torch_version`, `transformers_version`, `transformer_lens_version`
- `<run_id>_heads.csv`, one row per prompt × layer × head:
  - `run_id`, `prompt_id`, `category`, `layer`, `head`, `head_label`, `dla`, `dla_cosine`
  - `final_pos_entropy`, `final_pos_first_token_attention`, `final_pos_self_ref_attention`
  - `final_pos_top_key_position`, `final_pos_top_key_token`, `final_pos_top_key_attention`
  - `prev_token_score`
- `<run_id>_patching.csv`, one row per pair × layer × head:
  - `run_id`, `clean_prompt_id`, `corrupt_prompt_id`, `differing_positions`, `metric`, `layer`,
    `head`, `head_label`
  - `clean_logit_diff`, `corrupt_logit_diff`, `patched_logit_diff`, `effect`, `normalized_effect`
- `<run_id>_patching_mlp.csv`, one row per pair × layer:
  - `run_id`, `clean_prompt_id`, `corrupt_prompt_id`, `differing_positions`, `metric`, `layer`,
    `mlp_label`
  - `clean_logit_diff`, `corrupt_logit_diff`, `patched_logit_diff`, `effect`, `normalized_effect`
- `<run_id>_unembedding.csv`, one row per comparison answer pair:
  - `run_id`, `positive`, `negative`, `positive_id`, `negative_id`, `cosine_raw`, `cosine_effective`
  - Repeated on every row: `measured_positive`, `measured_negative`, `measured_norm_raw`,
    `measured_norm_effective`, `measured_token_cosine`, `random_abs_cosine_mean_raw`,
    `random_abs_cosine_p99_raw`, `random_abs_cosine_mean_effective`,
    `random_abs_cosine_p99_effective`, `n_random_pairs`

The Olmo 3 results from 2026-12-04 in `outputs/{sft,dpo,instruct}/` were run before the answer
instruction was added, so they use the bare question and have no `answer_instruction` column.
They also predate MLP patching and the cosine measures, so they have no `patching_mlp.csv`, no
`unembedding.csv`, and no `dla_cosine` or `component_dla_cosine` columns.

The results in `outputs_instructed/{sft,dpo,instruct}/` (2026-12-13, commit 77c33ac) used the
earlier instruction "Answer with Yes or No.", so their `generated_text` is a single word. Runs
with the current instruction are a different prompt and are not directly comparable to them.
`outputs_explained/{sft,dpo,instruct}/` (2026-12-14, commit 24cf76a) use the current
instruction.

All three sets predate the reply log-probability, so they have no `answer_*` columns and no
`metric` column in the patching CSVs; their patching is on the logit difference.

The reply log-probability results are in `outputs_reply_logprob/` (2026-12-21, commit ea3fe0a, run
with `--skip-patching`): `explained/{sft,dpo,instruct}/` uses the current instruction and
`instructed/{sft,dpo,instruct}/` uses "Answer with Yes or No.". Only `prompts.csv` is kept there,
because the heads and unembedding values are identical to those in `outputs_explained/` and
`outputs_instructed/`.

CSVs from the earlier GPT-2 Instruct runs (before the switch to Olmo) may still sit in
`outputs/`. They use the older column names (`final_pos_bos_attention`, `prompt_template`) and
have no stack or stage columns.

## Validity checks

`run_analysis` checks the row counts and that no logit difference is NaN. It also checks that
`sum(component_dla) + unembed_bias_diff == logit_diff` to within 1e-2 logits. For Olmo 3 the
unembedding bias is zero. The identity holds only if the final norm's gain is in the DLA
direction, so a warning means the per-component numbers shouldn't be trusted. bfloat16 alone can
push the error past the tolerance, so check in float32 before reading anything into it.
