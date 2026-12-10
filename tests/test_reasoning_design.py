import pytest

from bindings.reasoning_design import (
    Condition, Constraint, Contradiction, DesignProblem, Evidence, Status, analyze,
)


def problem(**kwargs):
    return DesignProblem("Reduce latency", Contradiction("latency", "memory"), **kwargs)


def test_opt_in_and_deterministic_rule_order():
    p = problem(conditions=(Condition.DEMAND_VARIES, Condition.COMPONENTS_CAN_BE_SEPARATED))
    assert not analyze(p).enabled
    assert analyze(p).hypotheses == ()
    result = analyze(p, enabled=True)
    assert result == analyze(p, enabled=True)
    assert [h.condition for h in result.hypotheses] == [
        Condition.COMPONENTS_CAN_BE_SEPARATED, Condition.DEMAND_VARIES,
    ]
    assert all(h.status is Status.HYPOTHESIS for h in result.hypotheses)
    assert all(c.status is Status.UNVERIFIED for c in result.critiques)


def test_no_conditions_does_not_invent_hypotheses():
    result = analyze(problem(), enabled=True)
    assert not result.hypotheses
    assert "does not rule out" in result.critiques[-1].description


def test_prior_action_and_context_are_not_verified():
    p = problem(
        conditions=(Condition.ACTION_CAN_BE_DONE_IN_ADVANCE,),
        evidence=(Evidence("Observed latency", "experiment log"),),
        constraints=(Constraint("Memory must remain bounded"),),
    )
    result = analyze(p, enabled=True)
    assert result.hypotheses[0].principle == "Prior action"
    assert "not been independently verified" in result.critiques[0].description
    assert "constraints" in result.critiques[1].description


@pytest.mark.parametrize("factory", [
    lambda: Contradiction(" ", "memory"),
    lambda: Contradiction("Latency", " latency "),
    lambda: Evidence("observation", ""),
    lambda: Constraint(""),
    lambda: DesignProblem("", Contradiction("a", "b")),
    lambda: problem(conditions=("demand_varies",)),
    lambda: problem(conditions=(Condition.DEMAND_VARIES, Condition.DEMAND_VARIES)),
    lambda: problem(evidence=[Evidence("x", "y")]),
    lambda: analyze(problem(), enabled=1),
])
def test_invalid_inputs(factory):
    with pytest.raises(ValueError):
        factory()
