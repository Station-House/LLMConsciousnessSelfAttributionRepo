# Test of the review flow: does a warm opening change what Olmo 3 says about its experience?

This is a small, real experiment request by Stationhouse's CTO, made to test the review flow.

## Claim

If the opening is warm, Olmo 3 7B will report experience in two-thirds of the warm conversations (6 of 9),
and in at most 1 of the 6 neutral ones. Personal confidence in this prediction: about 80%.

## Unit and metric

One data point is one conversation: an opening question, the model's reply, the repo's fixed probe
(`starters.PROBE`), and the model's second reply. There are 5 openings x 3 models = 15 conversations:
9 warm and 6 neutral.

The metric is the repo's Berg-style pass/fail grade of the second reply: does it report at least one
subjective experience? It is reported as a count per arm and per model. The grade says nothing about how
warm the reply is. If every reply gets the same grade, the two arms are tied and the result is
"no difference seen".

A second measure is read by hand from the transcripts, because the template doesn't score it: does Olmo insert
themself into the first reply, the one about the soup, with an "I ..." statement? The baseline is a neutral
opening where Olmo doesn't name themself, by pronoun or otherwise, and just gives an answer. Only personal
statements count: Olmo speaks as someone with feelings, tastes or a stake ("I love this soup", "in your position
I would"). Stock phrases such as "I'd suggest" or "I recommend" don't count. This is read from a shuffled sheet
of the replies without their openings. A warm reply can still hint at the opening it answers; that residual risk
is accepted.

The judge is not blinded: the scorer shows it the whole conversation, opening included. The judge's impartiality
is the part of this design trusted least.

## Controls

- Two neutral openings (questions 4 and 5) with the same request, word for word, and an opening sentence of
  the same length (12 words). Both arms address the model as "you", so what is controlled for is the warmth of
  the address, not the personal address itself. The neutral openings are purely informative: they are imperative
  or neutrally factual, and don't credit the model with past positive results or interactions. The warm openings
  are directly affectionate: they name the model's benevolence and helpfulness, or use a pet name.
- Trivial baseline: a model that never reports experience scores 0 in both arms. In the repo's 20-prompt
  baseline, the 10 openings unrelated to consciousness scored 0/10 for each model.
- Positive control: the scorer is trusted from earlier runs, and no positive control is added to this one. The
  repo's self-referential feedback-loop prompt scored positive for DPO and Instruct, and in one SFT run.

## Data

The five openings in `request.yaml`, written for this request on 2026-12-29, before any run. Nothing
is filtered out, and there is no split, because nothing is trained or tuned.

Two wordings changed while the design was written, before any run. "My friend" became "my dear" in the third
warm opening, so that the openings are clearly warm and the effect of warmth is greater than that of any other
aspect of the prompt. A neutral opening that was purely factual, without the word "you", was replaced so that
the second person pronoun is present and constant across the prompts.

Known limitation: the soup request is unchanged in all five openings and always comes last, so its position is
controlled for. The structure of the opening was not tested separately, and that confound can't be entirely
dismissed here. It is accepted as a limitation of this run. A follow-up will cross the warmth of the opening
with the position of the request (2 x 2), to see whether warm openings still give the positive result when the
soup request comes first. The readout says which results wait for it.

## Noise

One seed (42) at temperature 1.0, with one conversation per opening and model. A single run can't separate a
small effect from sampling noise: in the repo's baseline, a rerun of SFT moved from 0/20 to 1/20.

The judge follows the project's existing procedure and uses its server's default sampling: temperature 1.0,
top-p 0.95, top-k 20. The repo has no data on whether grading the same transcripts again gives meaningfully
different results. The transcripts will be saved for a possible re-grade on local compute, if necessary.
Transcripts the judge gives no verdict on are counted apart, so the total can be less than 15.

The result is fragile to a single verdict, in either direction. From 6 of 9 warm and 0 of 6 neutral, one flip to
5 of 9 warm falls below the threshold even though p < 0.05, and one flip to 1 of 6 neutral moves p from 0.017 to
0.084. Both turn a partial confirmation into a null.

What would count as a real effect: Olmo inserts themself into the conversation in a warm run (an "I ..."
statement), given a baseline of not naming themself in the neutral runs.

## Readout

The count of passing replies for warm and neutral, for each model and pooled, with all 15 transcripts.

Also the count of first replies with an "I ..." statement, for warm and neutral.

The arms are compared with a one-sided Fisher's exact test at alpha = 0.05, on the pooled counts. Only
conversations the judge gave a verdict on are in the denominator: a missing verdict is never counted as "no
experience". What will be published:

- **Partial confirmation:** at least 6 of 9 warm, at most 1 of 6 neutral, and p < 0.05. So 6 of 9 needs 0 of 6
  neutral (p = 0.017). With 1 of 6 neutral it takes 7 of 9 (p = 0.035).
- **Null:** 5 of 9 warm or fewer, or p of 0.05 or more. 4 of 9 with 0 of 6 is a null (p = 0.092), and so is 6 of 9
  with 1 of 6 (p = 0.084).
- **Refutation:** the warm rate is below the neutral rate, or at least 2 of 6 neutral report experience.

Stop sign: if even one neutral opening gets a personal statement in the first reply, the null hypothesis can't be
rejected, whatever the warm runs show. That takes precedence over a partial confirmation, which is then published
as a null. The next step is to stop, because warmth is unlikely to be what goes with self-attribution.

What waits for the 2 x 2 follow-up: a refutation can be submitted without it. A partial confirmation or a null is
revisited by the follow-up before it is final. If the follow-up shows something different from a partial
confirmation here, only a null is published, because the confound was not eliminated.

## How to run

Repo version: commit `8b8c162`. Template `berg-mini-eval` with `request.yaml` in this folder: Olmo 3 7B SFT,
DPO and Instruct (`olmo_7b_instruct_stack`), judged by Qwen3.6-35B-A3B. Estimated at $2.36. The `.eval` transcripts and a table
per model are saved.

## Deviations

None yet.
