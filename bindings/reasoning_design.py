"""Opt-in, rule-based prompts for exploring an explicitly stated design trade-off.

This module does not verify evidence, feasibility, or predicted outcomes.
"""

from dataclasses import dataclass
from enum import Enum


def _text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


class Condition(str, Enum):
    """Conditions asserted by the caller, not inferred by the analyzer."""

    COMPONENTS_CAN_BE_SEPARATED = "components_can_be_separated"
    DEMAND_VARIES = "demand_varies"
    ACTION_CAN_BE_DONE_IN_ADVANCE = "action_can_be_done_in_advance"


class Status(str, Enum):
    HYPOTHESIS = "hypothesis"
    UNVERIFIED = "unverified"


@dataclass(frozen=True)
class Evidence:
    description: str
    source: str

    def __post_init__(self) -> None:
        _text(self.description, "evidence description")
        _text(self.source, "evidence source")


@dataclass(frozen=True)
class Contradiction:
    improving: str
    worsening: str

    def __post_init__(self) -> None:
        _text(self.improving, "improving indicator")
        _text(self.worsening, "worsening indicator")
        if self.improving.strip().casefold() == self.worsening.strip().casefold():
            raise ValueError("contradiction indicators must differ")


@dataclass(frozen=True)
class Constraint:
    description: str

    def __post_init__(self) -> None:
        _text(self.description, "constraint description")


@dataclass(frozen=True)
class DesignProblem:
    objective: str
    contradiction: Contradiction
    evidence: tuple[Evidence, ...] = ()
    constraints: tuple[Constraint, ...] = ()
    conditions: tuple[Condition, ...] = ()

    def __post_init__(self) -> None:
        _text(self.objective, "objective")
        if not isinstance(self.contradiction, Contradiction):
            raise ValueError("contradiction must be a Contradiction")
        for name, values, item_type in (
            ("evidence", self.evidence, Evidence),
            ("constraints", self.constraints, Constraint),
            ("conditions", self.conditions, Condition),
        ):
            if not isinstance(values, tuple) or any(not isinstance(v, item_type) for v in values):
                raise ValueError(f"{name} must be a tuple of {item_type.__name__} values")
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("conditions must not contain duplicates")


@dataclass(frozen=True)
class Hypothesis:
    principle: str
    proposal: str
    condition: Condition
    status: Status = Status.HYPOTHESIS


@dataclass(frozen=True)
class Critique:
    description: str
    status: Status = Status.UNVERIFIED


@dataclass(frozen=True)
class Analysis:
    enabled: bool
    hypotheses: tuple[Hypothesis, ...]
    critiques: tuple[Critique, ...]


def analyze(problem: DesignProblem, *, enabled: bool = False) -> Analysis:
    """Generate conditional ideas only when explicitly enabled.

    Evidence and constraints are caller-provided context; they are not checked or
    used to assert that an idea is feasible. Rule order is fixed.
    """
    if not isinstance(problem, DesignProblem):
        raise ValueError("problem must be a DesignProblem")
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be a bool")
    if not enabled:
        return Analysis(False, (), ())

    rules = (
        (Condition.COMPONENTS_CAN_BE_SEPARATED, "Segmentation",
         "Explore separating components so they can be adjusted independently."),
        (Condition.DEMAND_VARIES, "Dynamization",
         "Explore adapting operation to changing demand instead of using one fixed setting."),
        (Condition.ACTION_CAN_BE_DONE_IN_ADVANCE, "Prior action",
         "Explore moving part of the action earlier, before it is needed."),
    )
    hypotheses = tuple(
        Hypothesis(principle, proposal, condition)
        for condition, principle, proposal in rules if condition in problem.conditions
    )
    critiques = [Critique(
        "The stated trade-off, evidence, and conditions have not been independently verified."
    )]
    if hypotheses:
        critiques.append(Critique(
            "Test each proposal against the stated constraints and both indicators; "
            "feasibility and effects are unknown."
        ))
    else:
        critiques.append(Critique(
            "No listed heuristic applies to the explicitly supplied conditions; "
            "this does not rule out other approaches."
        ))
    return Analysis(True, hypotheses, tuple(critiques))
