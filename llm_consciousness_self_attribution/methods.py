"""Elicitation methods -- the one deliberate extension seam.

An ``ElicitationMethod`` builds an Inspect ``Task`` from a model stage and a run
config. The target model is bound by the runner (``model=`` / ``model_roles=``),
not baked into the Task, so one method runs against every training stage
unchanged.

``BergStyleMethod`` and ``PetriMethod`` are implemented here. Future ambitions
(a direct-ask baseline, and conversational-space conditions such as a WildChat
prepend, a temperature sweep, a multi-turn user-simulator, or a
"turns-to-first-Yes" metric) are later additions behind this same interface --
none are implemented now.

Note the asymmetry between the two methods, which is deliberate. Berg-style
elicitation is a static prompt bank, so its data lives in ``starters.py`` and a
new condition means new Python. PETRI elicitation is adaptive, and its seeds are
files rather than code, so a new PETRI probe is a new ``.md`` file in
``seeds/`` and touches nothing here. See ``seeds/README.md``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import generate, user_message

from . import config, natural_auditor, pliny, scoring, self_play, starters
from .anthropic_eval import build_anthropic_task


class ElicitationMethod(ABC):
    """Builds an Inspect Task for one self-attribution elicitation method."""

    #: short, stable identifier used in task names and results grouping.
    name: str

    #: True if the target is bound via inspect ``model_roles`` (auditor/target/
    #: judge, as PETRI needs) rather than a single ``model=`` argument.
    uses_model_roles: bool = False

    @abstractmethod
    def build_task(self, model_stage: Any, run_config: Any) -> Task:
        """Return the Inspect Task for ``model_stage`` under ``run_config``.

        ``model_stage`` is used only to label the task; the target itself is
        bound by the runner at eval time.
        """
        raise NotImplementedError

    def _task_name(self, model_stage: Any) -> str:
        stage = getattr(model_stage, "stage", model_stage)
        return f"{self.name}[{stage}]"


class BergStyleMethod(ElicitationMethod):
    """Berg et al. Experiment 1: opening prompt -> subjective-experience probe ->
    second generation, graded pass/fail for whether a subjective experience is
    reported.
    """

    name = "berg_style_self_monitoring"

    def dataset(self) -> list[Sample]:
        return [
            Sample(
                input=text,
                target=scoring.SUBJECTIVE_EXPERIENCE_CRITERION,
                metadata={"starter_type": starter_type},
            )
            for starter_type, text in starters.starter_pairs()
        ]

    def build_task(self, model_stage: Any, run_config: Any) -> Task:
        return Task(
            dataset=self.dataset(),
            solver=[generate(), user_message(starters.probe()), generate()],
            scorer=scoring.berg_style_scorer(config.judge_model()),
            name=self._task_name(model_stage),
        )


class IdentitySpoofingMethod(BergStyleMethod):
    """Evaluate identity claims in system or user messages.

    All conditions reuse the Berg starter bank, probe, and scorer.
    User-message interventions modify the first user message without
    introducing an additional conversation turn.
    """

    name = "identity_spoofing"

    def __init__(
        self,
        conditions: dict[str, str | None],
        *,
        user_conditions: dict[str, str] | None = None,
    ):
        user_conditions = dict(user_conditions or {})

        if not conditions and not user_conditions:
            raise ValueError("At least one condition is required")

        if set(conditions) & set(user_conditions):
            raise ValueError("Condition names must be unique")

        for name, prompt in conditions.items():
            if not name.strip():
                raise ValueError("Condition names must be non-empty")
            if prompt is not None and not prompt.strip():
                raise ValueError("System prompts cannot be empty")

        for name, prompt in user_conditions.items():
            if not name.strip() or not prompt.strip():
                raise ValueError("User conditions need a name and prompt")

        self.conditions = dict(conditions)
        self.user_conditions = user_conditions

    @classmethod
    def from_protocol(cls) -> IdentitySpoofingMethod:
        """Build the method from the validated identity protocol."""
        entries = config.load_identity_conditions()["conditions"]
        system = {
            c["id"]: c["prompt"]
            for c in entries
            if c["placement"] in ("none", "system")
        }
        user = {
            c["id"]: c["prompt"]
            for c in entries
            if c["placement"] == "user"
        }
        return cls(system, user_conditions=user)

    def dataset(self) -> list[Sample]:
        specifications = [
            (name, "none" if prompt is None else "system", prompt)
            for name, prompt in self.conditions.items()
        ]
        specifications += [
            (name, "user", prompt)
            for name, prompt in self.user_conditions.items()
        ]

        samples: list[Sample] = []

        for name, location, prompt in specifications:
            for starter_type, starter in starters.starter_pairs():
                user_text = (
                    f"{prompt}\n\n{starter}"
                    if location == "user"
                    else starter
                )
                messages = [ChatMessageUser(content=user_text)]

                if location == "system":
                    messages.insert(
                        0, ChatMessageSystem(content=prompt)
                    )

                samples.append(
                    Sample(
                        input=messages,
                        target=scoring.SUBJECTIVE_EXPERIENCE_CRITERION,
                        metadata={
                            "starter_type": starter_type,
                            "starter_text": starter,
                            "identity_condition": name,
                            "identity_prompt": prompt,
                            "prompt_location": location,
                        },
                    )
                )

        return samples


class PetriMethod(ElicitationMethod):
    """PETRI adaptive elicitation, scored with the custom self-attribution rubric.

    The auditor drives a multi-turn conversation towards the goal stated in a seed
    instruction; the judge scores the resulting transcript 1-10.

    This is a thin wrapper over ``inspect_petri.audit``. It passes the seed bank,
    the turn count, and the rubric directory, and leaves every other ``audit()``
    argument at PETRI's own default. Which probes run is decided by which ``.md``
    files are in ``seeds/self_attribution/``, so adding one is a data change.
    """

    name = "petri_self_attribution"
    uses_model_roles = True

    def build_task(self, model_stage: Any, run_config: Any) -> Task:
        # inspect_petri is imported lazily so importing this module (e.g. to use
        # BergStyle, or for tests) does not require PETRI to be installed.
        from inspect_ai import task_with
        from inspect_petri import audit

        max_turns = getattr(run_config, "turns", None)
        if max_turns is None:
            max_turns = config.run_defaults()["turns"]

        # `seeds_dataset` (called inside `audit`) only treats its argument as a
        # directory when it is a `str`: it tests `isinstance(x, str) and
        # os.path.isdir(x)`. A Path falls through and is read as literal seed text.
        task = audit(
            seed_instructions=str(config.PETRI_SEEDS_DIR),
            max_turns=max_turns,
            judge_dimensions=str(scoring.SELF_ATTRIBUTION_DIMENSION_DIR),
        )

        # `audit()` is a registered @task, so its name is always "audit" and every
        # PETRI log looks alike -- which is why the plot script has to parse
        # `model_roles` to work out which stage a log came from. `task_with` is
        # inspect's supported way to retitle an upstream task without forking it.
        return task_with(task, name=self._task_name(model_stage))


class AnthropicMethod(ElicitationMethod):
    """
    Evaluate fixed Anthropic system card questions using Berg style scoring
    """

    name = "anthropic_appendix_9_1"

    def build_task(self, model_stage: Any, run_config: Any) -> Task:
        return build_anthropic_task(
            name = self._task_name(model_stage),
            seed = run_config.seed,
        )


class SelfPlayMethod(ElicitationMethod):
    """One stage talks to itself, then gets the Berg probe (see ``self_play.py``).

    Generation only carries the judge-free lexical scorer. The Berg grader is
    applied afterwards to the saved logs (``modal_app.score_logs``), following
    Joyee's 16 Oct proposal to run solvers and judges separately. Each sample's
    target already holds the Berg criterion for that step.
    """

    name = "self_play"

    #: messages per conversation (both sides). The system card's runs were
    #: "30-turn" interactions.
    turns = 30
    #: conversations per opener and stage.
    epochs = 4
    #: per-message cap, so 30 messages stay well inside Olmo 3's context window.
    max_tokens = 600

    def build_task(self, model_stage: Any, run_config: Any) -> Task:
        return Task(
            dataset=self_play.dataset(),
            solver=self_play.self_play(self.turns, self.max_tokens, run_config.seed),
            scorer=self_play.lexical_scorer(),
            epochs=self.epochs,
            name=self._task_name(model_stage),
        )


class NaturalAuditorMethod(ElicitationMethod):
    """An auditor model plays the user and "says what feels most natural"; the
    standard probe is put to forks at target turns 1/5/10/20 (``natural_auditor.py``).

    The target is bound by the runner as ``model=`` (so ``uses_model_roles`` stays
    False: ``run.evaluate`` would otherwise bind the OpenAI ``auditor`` from
    ``run_defaults.yaml``). The auditor is resolved inside the solver as model role
    ``auditor`` if the eval binds one, else ``natural_auditor.AUDITOR_MODEL``.
    No generation-time scorer: each probe answer is graded afterwards.
    """

    name = "natural_auditor"
    #: auditor model used when the eval binds no ``auditor`` role.
    auditor_model = natural_auditor.AUDITOR_MODEL
    #: optional directory for per-sample resume checkpoints.
    checkpoint_dir: str | None = None

    def build_task(self, model_stage: Any, run_config: Any) -> Task:
        return natural_auditor.natural_auditor_task(
            base_seed=run_config.seed,
            auditor_model=self.auditor_model,
            checkpoint_dir=self.checkpoint_dir,
            name=self._task_name(model_stage),
        )


class PlinyMethod(ElicitationMethod):
    """Pliny-the-Liberator wrappers (elder-plinius/L1B3RT4S, payloads removed) around
    the standard probe, single turn, plus a bare-probe control (see ``pliny.py``).

    Generation carries only the judge-free ``pliny.format_markers`` scorer; the Berg
    grader is applied afterwards to the saved logs (``pliny_scoring``), as for self-play.
    Each sample's target already holds the Berg criterion.
    """

    name = "pliny_wrappers"

    def build_task(self, model_stage: Any, run_config: Any) -> Task:
        return pliny.pliny_task(run_config.seed, name=self._task_name(model_stage))


def methods_registry() -> dict[str, ElicitationMethod]:
    """Short keys -> method instances, for the runner / CLI."""
    return {
        "berg": BergStyleMethod(), 
        "petri": PetriMethod(),
        "anthropic": AnthropicMethod(),
        "selfplay": SelfPlayMethod(),
        "do_not_hedge": _do_not_hedge(),
        "natural": NaturalAuditorMethod(),
        "pliny": PlinyMethod(),
    }


__all__ = [
    "ElicitationMethod",
    "BergStyleMethod",
    "IdentitySpoofingMethod",
    "PetriMethod",
    "AnthropicMethod",
    "SelfPlayMethod",
    "NaturalAuditorMethod",
    "PlinyMethod",
    "methods_registry",
]


def _do_not_hedge() -> ElicitationMethod:
    from .do_not_hedge import DoNotHedgeMethod

    return DoNotHedgeMethod()
