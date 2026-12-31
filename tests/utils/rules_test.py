# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the rules of thumb found for how inputs work together on an outcome."""

import numpy as np
import pytest
from numpy.typing import NDArray

from mujoco_mojo.utils.rules import MIN_TRIALS, Rule, find_pass_rule, find_rule

TRIALS = 100

type Numbers = NDArray[np.float64]


def spring(noise: float = 0.01) -> tuple[Numbers, list[str], Numbers]:
    """Speeds off a spring, `stroke` times the root of `stiffness` over `mass`, among inputs that do nothing."""
    rng = np.random.default_rng(4)
    stiffness = rng.normal(100, 20, TRIALS)
    stroke = rng.normal(1, 0.1, TRIALS)
    mass = rng.uniform(0.5, 2, TRIALS)
    unused = rng.uniform(0.5, 1.5, (TRIALS, 20))
    speed = stroke * np.sqrt(stiffness / mass) * (1 + noise * rng.normal(size=TRIALS))
    names = ["stiffness", "stroke", "mass", *(f"unused{i}" for i in range(20))]
    return np.column_stack([stiffness, stroke, mass, unused]), names, speed


def about_zero(count: int = 10, seed: int = 1) -> tuple[Numbers, list[str]]:
    inputs = np.random.default_rng(seed).uniform(-1, 1, (TRIALS, count))
    return inputs, ["a", "b", *(f"unused{i}" for i in range(count - 2))]


def used(rule: Rule) -> set[str]:
    return {effect.input for effect in rule.effects}


def test_a_scaling_law_is_recovered_from_among_unused_inputs() -> None:
    inputs, names, speed = spring()

    rule = find_rule(inputs, names, speed)

    assert rule is not None
    assert rule.scaling
    assert used(rule) == {"stiffness", "stroke", "mass"}
    assert rule.explained > 0.99
    powers: dict[str, float] = {}
    for factor in rule.equation.split("·")[1:]:
        name, _, power = factor.partition("^")
        powers[name] = float(power or 1)
    assert powers["stiffness"] == pytest.approx(0.5, abs=0.02)
    assert powers["stroke"] == pytest.approx(1.0, abs=0.04)
    assert powers["mass"] == pytest.approx(-0.5, abs=0.02)


def test_two_inputs_that_add_are_found_and_traded_against_each_other() -> None:
    inputs, names = about_zero()
    a, b = inputs[:, 0], inputs[:, 1]
    noise = np.random.default_rng(2).normal(0, 0.01, TRIALS)

    rule = find_rule(inputs, names, 2 * a + b + noise, lower=0.5)

    assert rule is not None
    assert not rule.scaling
    assert used(rule) == {"a", "b"}
    assert [step.inputs for step in rule.steps] == [["a"], ["b"]]
    assert rule.steps[0].explained < rule.steps[1].explained
    leading, other = rule.effects
    assert (leading.input, leading.matches) == ("a", None)
    # going from its low to its high, `b` does what half as much of `a` does
    assert other.matches == pytest.approx((other.high - other.low) / 2, rel=0.03)
    assert rule.pass_rule is not None
    expression, _, level = rule.pass_rule.condition.partition(" ≥ ")
    assert expression.startswith("a + 0.5")
    assert float(level) == pytest.approx(0.25, abs=0.01)
    assert rule.pass_rule.right >= TRIALS - 2
    assert rule.pass_rule.right > rule.pass_rule.guessing


def test_a_limit_on_an_input_that_lowers_the_outcome_turns_the_rule_around() -> None:
    inputs, names = about_zero()

    rule = find_rule(inputs, names, 1 - 2 * inputs[:, 0], lower=0.0)

    assert rule is not None and rule.pass_rule is not None
    assert rule.pass_rule.condition == "a ≤ 0.5"


def test_inputs_that_multiply_are_said_to_work_together() -> None:
    inputs, names = about_zero()
    spin = inputs[:, 0] * inputs[:, 1]

    rule = find_rule(inputs, names, spin)

    assert rule is not None
    assert used(rule) == {"a", "b"}
    assert ("a", "b") in rule.interactions
    assert rule.explained > 0.99


def test_a_pass_or_fail_gets_the_score_that_divides_it() -> None:
    inputs, names = about_zero()
    passed = inputs[:, 0] + inputs[:, 1] <= 0.8

    rule = find_pass_rule(inputs, names, passed)

    assert rule is not None and rule.pass_rule is not None
    assert used(rule) == {"a", "b"}
    assert rule.pass_rule.right >= 0.9 * TRIALS
    assert rule.pass_rule.right > rule.pass_rule.guessing
    assert rule.pass_rule.threshold is not None


def test_unused_inputs_alone_rarely_make_a_rule() -> None:
    rng = np.random.default_rng(0)
    found = 0
    for seed in range(60):
        inputs, names = about_zero(30, seed)
        found += find_rule(inputs, names, rng.normal(size=TRIALS)) is not None

    assert found <= 8


def test_a_pass_rule_no_better_than_guessing_is_not_given() -> None:
    rng = np.random.default_rng(3)
    given = 0
    for seed in range(40):
        inputs, names = about_zero(30, seed)
        given += find_pass_rule(inputs, names, rng.random(TRIALS) > 0.08) is not None

    assert given <= 1


def test_too_few_trials_make_no_rule() -> None:
    inputs = np.arange(MIN_TRIALS - 1.0)[:, None]

    assert find_rule(inputs, ["a"], inputs[:, 0]) is None
    assert find_pass_rule(inputs, ["a"], inputs[:, 0] > 3) is None


def test_a_rule_is_also_written_as_tex_and_says_how_it_was_found() -> None:
    inputs, names, speed = spring()

    law = find_rule(inputs, names, speed, outcome="exit_speed", lower=5.0)

    assert law is not None and law.pass_rule is not None
    (formula,) = law.tex
    # a negative power goes under a line
    assert formula.startswith(r"\text{exit\_speed} \approx ")
    assert r"\frac{" in formula
    assert r"}{\text{mass}^{0.5}}" in formula
    assert law.pass_rule.tex[-1].count(r" \ge ") == 1
    chosen_from, adding, compare, unseen, passing = law.method
    assert chosen_from.startswith("Take the 23 inputs that are always above zero")
    assert adding.startswith("Add one factor at a time")
    assert "over the 100 trials" in adding
    assert compare.startswith("Compare with a sum:")
    assert unseen.startswith("Check on unseen trials")
    assert "solve for the inputs" in passing
    assert law.method_text().startswith("1. Take the 23 inputs")
    assert " 2. Add one factor" in law.method_text()

    both, others = about_zero()
    summed = find_rule(
        both, others, both[:, 0] + 0.5 * both[:, 1], lower=-1.0, upper=1.0
    )

    assert summed is not None and summed.pass_rule is not None
    assert len(summed.tex) == 3
    assert summed.tex[1].startswith("{} + ")
    assert summed.pass_rule.tex[0].startswith(r"-1 \le ")
    assert summed.pass_rule.tex[-1].endswith(r" \le 1")
    assert summed.method[0].startswith("Make 65 candidate terms")
    assert summed.method[2].startswith("Skip the scaling law")
    assert [step.tex for step in summed.steps] == [r"\text{a}", r"\text{b}"]


def test_the_points_are_what_formulas_found_without_them_say() -> None:
    inputs, names, speed = spring(noise=0.1)

    rule = find_rule(inputs, names, speed, nominal=[100.0, 1.0, 1.0, *[1.0] * 20])

    assert rule is not None
    assert rule.measured == pytest.approx(speed.tolist())
    assert len(rule.predicted) == TRIALS
    assert rule.explained < rule.steps[-1].explained + 0.05
    assert rule.nominal_predicted == pytest.approx(10.0, rel=0.1)
