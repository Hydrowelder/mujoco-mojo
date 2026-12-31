# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Rules of thumb for how inputs work together on an outcome: a short formula over as many of them as it takes, what each input is worth against the leading one, and where the formula meets the outcome's limits.

A formula is either a sum of inputs, their squares and their products in pairs, or a scaling law, the inputs raised to powers and multiplied, such as `3.1·stiffness^0.5·mass^-0.5`. Terms are added one at a time, the one explaining most first, and only while it explains more than chance would give the best of all the candidates. How good a formula is, is measured on trials held out while it was found.

A formula describes the trials it was found in. It says nothing past the values their inputs took.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, Field

from mujoco_mojo.utils.tex import tex_name, tex_number, tex_sum

__all__ = [
    "MIN_TRIALS",
    "InputEffect",
    "PassRule",
    "Rule",
    "RuleStep",
    "find_pass_rule",
    "find_rule",
]

MIN_TRIALS = 20
"""The fewest trials a formula is looked for in."""

MAX_TERMS = 6
"""The most terms a formula takes, past which it is no rule of thumb."""

# a term has to explain at least this share more to be worth stating
_MIN_GAIN = 0.005

# how often unused inputs alone may put a term in a formula
_CHANCE = 0.05

_FOLDS = 5

# the share of held out variation a scaling law has to win by, since a sum is easier to read
_BETTER_BY = 0.002

# a formula that explains less than this of trials it was not found in is not worth stating
_MIN_HELD_OUT = 0.1

# a pass rule has to get this many more trials right than guessing does, or this share of them if that is more
_MIN_BETTER = 3
_MIN_BETTER_SHARE = 0.02

type Numbers = NDArray[np.float64]

# the inputs of a term, each with its power
type _Term = tuple[tuple[int, int], ...]


class RuleStep(BaseModel):
    """One term of a formula, in the order they were added."""

    term: str
    """Such as `pz_stroke·mz_stroke` or `mass²`."""

    tex: str
    """The term as TeX."""

    inputs: list[str]
    """The inputs the term uses."""
    explained: float
    """The share of the outcome's variation explained with this term and those before it, over the trials fitted."""


class InputEffect(BaseModel):
    """What one input of a formula does, with the others at their means."""

    input: str
    """The key of the input."""
    low: float
    """Its 10th percentile among the trials."""

    high: float
    """Its 90th."""

    effect: float
    """How much the formula changes as the input goes from `low` to `high`."""

    matches: float | None = None
    """The change in the leading input that does the same, for trading one against the other. `None` for the leading one, or when its effect is not steady enough to be traded."""


class PassRule(BaseModel):
    """Where a formula says trials pass."""

    condition: str
    """Such as `pz_stroke + 0.93·mz_stroke ≥ 1.83`."""

    tex: list[str]
    """The condition as TeX, in pieces it can be broken between."""

    right: int
    """How many trials it gets right, each judged by a formula found without it."""

    trials: int
    """How many trials were judged."""
    guessing: int
    """How many calling every trial by the more common verdict would get right."""

    threshold: float | None = None
    """For a pass or fail, the score above which the formula calls a trial a pass."""


class Rule(BaseModel):
    """A formula for an outcome."""

    equation: str
    """The formula's right side."""

    tex: list[str]
    """The whole formula as TeX, outcome included, in pieces it can be broken between."""

    method: list[str] = Field(default_factory=list)
    """How the formula was found: the steps taken, in order, with the numbers of this search."""

    scaling: bool
    """Whether it is a scaling law rather than a sum."""

    explained: float
    """The share of the outcome's variation explained on trials held out while the formula was found, from 0 to 1."""

    steps: list[RuleStep]
    """The terms in the order they were added."""

    effects: list[InputEffect]
    """The leading input first."""

    interactions: list[tuple[str, str]] = Field(default_factory=list)
    """Pairs of inputs a sum multiplies, so that what one does depends on the other."""

    pass_rule: PassRule | None = None
    """For an outcome with limits."""

    measured: list[float]
    """The outcome in each trial, in the order given."""

    predicted: list[float]
    """What a formula found without each trial says of it."""

    nominal_predicted: float | None = None
    """What the formula says of the nominal trial."""

    def method_text(self) -> str:
        """The steps of `method` in one line, numbered."""
        return " ".join(f"{i}. {step}" for i, step in enumerate(self.method, 1))


@dataclass(frozen=True)
class _Model:
    """A fitted formula."""

    scaling: bool
    terms: list[_Term]
    coefficients: Numbers
    """The constant first. A scaling law's constant is the logarithm of its factor, and the rest are its powers."""

    centers: Numbers
    """What each input of a sum is measured from."""

    explained_after: list[float]
    candidates: int
    """How many terms there were to choose from."""

    def predict(self, inputs: Numbers) -> Numbers:
        if self.scaling:
            logs = [np.log(inputs[:, i]) for ((i, _),) in self.terms]
            design = np.column_stack([np.ones(len(inputs)), *logs])
            return np.exp(design @ self.coefficients)
        away = inputs - self.centers
        columns = [_product(away, term) for term in self.terms]
        return np.column_stack([np.ones(len(inputs)), *columns]) @ self.coefficients

    def used(self) -> list[int]:
        """The inputs the formula reads, in the order they came into it."""
        return list(dict.fromkeys(i for term in self.terms for i, _ in term))


def _product(columns: Numbers, term: _Term) -> Numbers:
    result = np.ones(len(columns))
    for index, power in term:
        result = result * columns[:, index] ** power
    return result


def _candidates(
    inputs: Numbers, scaling: bool, centers: Numbers, spreads: Numbers
) -> tuple[Numbers, list[_Term]]:
    """Every term a formula could take, as columns."""
    count = inputs.shape[1]
    terms: list[_Term] = []
    if scaling:
        usable = [i for i in range(count) if np.all(inputs[:, i] > 0)]
        columns = [np.log(inputs[:, i]) for i in usable]
        terms.extend(((i, 1),) for i in usable)
    else:
        scaled = (inputs - centers) / spreads
        terms.extend(((i, 1),) for i in range(count))
        terms.extend(((i, 2),) for i in range(count))
        terms.extend(
            ((i, 1), (j, 1)) for i, j in itertools.combinations(range(count), 2)
        )
        columns = [_product(scaled, term) for term in terms]
    if not columns:
        return np.empty((len(inputs), 0)), []
    return np.column_stack(columns), terms


def _select(columns: Numbers, y: Numbers) -> tuple[list[int], list[float]]:
    """Which columns to take, one at a time, and the share of the variation of `y` explained after each."""
    from scipy import stats

    count, candidates = columns.shape
    residual = y - y.mean()
    total = float(residual @ residual)
    left = columns - columns.mean(axis=0)
    size = np.sum(left**2, axis=0)
    chosen: list[int] = []
    explained: list[float] = []
    while candidates and total > 0 and len(chosen) < MAX_TERMS:
        norms = np.sum(left**2, axis=0)
        # a column the chosen ones already account for has nothing left to give
        fresh = norms > 1e-8 * np.maximum(size, np.finfo(float).tiny)
        gains = np.where(fresh, (left.T @ residual) ** 2 / np.where(fresh, norms, 1), 0)
        best = int(np.argmax(gains))
        gain = float(gains[best])
        free = count - len(chosen) - 2
        if free < 5 or gain / total < _MIN_GAIN:
            break
        rest = max(float(residual @ residual) - gain, 1e-30 * total)
        # held to a stricter level the more candidates there were to be the best of
        if stats.f.sf(gain / (rest / free), 1, free) > _CHANCE / candidates:
            break
        direction = left[:, best] / np.sqrt(norms[best])
        residual = residual - direction * (direction @ residual)
        left = left - np.outer(direction, direction @ left)
        chosen.append(best)
        explained.append(min(1 - float(residual @ residual) / total, 1.0))
    return chosen, explained


def _fit(inputs: Numbers, y: Numbers, scaling: bool) -> _Model:
    # rounded, so the equation can name them exactly
    centers = np.array([float(f"{mean:.3g}") for mean in inputs.mean(axis=0)])
    spreads = inputs.std(axis=0)
    spreads[spreads == 0] = 1.0
    target = np.log(y) if scaling else y
    columns, candidates = _candidates(inputs, scaling, centers, spreads)
    chosen, explained = _select(columns, target)
    design = np.column_stack([np.ones(len(y)), columns[:, chosen]])
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    terms = [candidates[i] for i in chosen]
    if not scaling:
        # back from the scaled inputs the terms were chosen in
        coefficients[1:] /= [np.prod([spreads[i] ** p for i, p in t]) for t in terms]
    return _Model(
        scaling=scaling,
        terms=terms,
        coefficients=coefficients,
        centers=centers,
        explained_after=explained,
        candidates=len(candidates),
    )


def _folds(count: int) -> list[NDArray[np.intp]]:
    return np.array_split(np.random.default_rng(0).permutation(count), _FOLDS)


def _held_out(inputs: Numbers, y: Numbers, scaling: bool) -> Numbers:
    """What a formula found without each trial says of it."""
    predicted = np.empty(len(y))
    for held in _folds(len(y)):
        kept = np.setdiff1d(np.arange(len(y)), held)
        predicted[held] = _fit(inputs[kept], y[kept], scaling).predict(inputs[held])
    return predicted


def _share(y: Numbers, predicted: Numbers) -> float:
    total = float(np.sum((y - y.mean()) ** 2))
    if total == 0 or not np.all(np.isfinite(predicted)):
        return 0.0
    return min(max(1 - float(np.sum((y - predicted) ** 2)) / total, 0.0), 1.0)


def _number(value: float) -> str:
    return f"{value:.4g}"


@dataclass(frozen=True)
class _Factor:
    """An input as a formula reads it."""

    name: str
    power: str = "1"
    center: float = 0.0
    """What the input is measured from."""

    def plain(self) -> str:
        base = self.name
        if self.center:
            sign = "-" if self.center > 0 else "+"
            base = f"({base} {sign} {_number(abs(self.center))})"
        return base + {"1": "", "2": "²"}.get(self.power, f"^{self.power}")

    def tex(self) -> str:
        base = tex_name(self.name)
        if self.center:
            sign = "-" if self.center > 0 else "+"
            base = f"({base} {sign} {tex_number(abs(self.center))})"
        return base if self.power == "1" else f"{base}^{{{self.power}}}"


@dataclass(frozen=True)
class _Product:
    """One product of a formula: its factors, and a coefficient unless that is 1."""

    coefficient: float | None
    factors: tuple[_Factor, ...] = ()

    def tex(self) -> str:
        """The factors as TeX, those of a negative power under a line."""
        up = [f for f in self.factors if not f.power.startswith("-")]
        down = [
            replace(f, power=f.power[1:])
            for f in self.factors
            if f.power.startswith("-")
        ]
        over = r" \cdot ".join(f.tex() for f in up)
        if not down:
            return over
        under = r" \cdot ".join(f.tex() for f in down)
        return rf"\frac{{{over or 1}}}{{{under}}}"


def _plain(products: Sequence[_Product]) -> str:
    text = ""
    for product in products:
        negative = product.coefficient is not None and product.coefficient < 0
        factors = (
            [] if product.coefficient is None else [_number(abs(product.coefficient))]
        )
        written = "·".join([*factors, *(f.plain() for f in product.factors)])
        if text:
            text += f" {'-' if negative else '+'} {written}"
        else:
            text = f"-{written}" if negative else written
    return text


def _tex(products: Sequence[_Product]) -> list[str]:
    return tex_sum([(product.coefficient, product.tex()) for product in products])


def _law(model: _Model, names: Sequence[str]) -> tuple[_Factor, ...]:
    """The inputs of a scaling law, each raised to its power."""
    powers = model.coefficients[1:].tolist()
    return tuple(
        _Factor(names[index], f"{power:.2g}")
        for ((index, _),), power in zip(model.terms, powers)
    )


def _formula(model: _Model, names: Sequence[str]) -> list[_Product]:
    if model.scaling:
        return [_Product(float(np.exp(model.coefficients[0])), _law(model, names))]
    products = [_Product(float(model.coefficients[0]))]
    for term, value in zip(model.terms, model.coefficients[1:].tolist()):
        factors = tuple(
            _Factor(names[i], str(p), float(model.centers[i])) for i, p in term
        )
        products.append(_Product(value, factors))
    return products


def _step(names: Sequence[str], term: _Term, explained: float) -> RuleStep:
    product = _Product(None, tuple(_Factor(names[i], str(p)) for i, p in term))
    return RuleStep(
        term="·".join(factor.plain() for factor in product.factors),
        tex=product.tex(),
        inputs=[names[i] for i, _ in term],
        explained=explained,
    )


@dataclass(frozen=True)
class _Condition:
    """A sum held between limits."""

    products: list[_Product]
    lower: float | None
    upper: float | None

    def plain(self) -> str:
        text = _plain(self.products)
        if self.lower is not None:
            text = (
                f"{_number(self.lower)} ≤ {text}"
                if self.upper is not None
                else f"{text} ≥ {_number(self.lower)}"
            )
        if self.upper is not None:
            text += f" ≤ {_number(self.upper)}"
        return text

    def tex(self) -> list[str]:
        pieces = _tex(self.products)
        if self.lower is not None:
            if self.upper is not None:
                pieces[0] = rf"{tex_number(self.lower)} \le {pieces[0]}"
            else:
                pieces[-1] += rf" \ge {tex_number(self.lower)}"
        if self.upper is not None:
            pieces[-1] += rf" \le {tex_number(self.upper)}"
        return pieces


def _condition(
    model: _Model,
    names: Sequence[str],
    leading: int,
    lower: float | None,
    upper: float | None,
) -> _Condition:
    """The formula between the limits, solved for the combination of inputs where its shape allows."""
    if model.scaling:
        factor = float(np.exp(model.coefficients[0]))
        return _Condition(
            [_Product(None, _law(model, names))],
            None if lower is None else lower / factor,
            None if upper is None else upper / factor,
        )
    if not all(len(t) == 1 and t[0][1] == 1 for t in model.terms):
        return _Condition(_formula(model, names), lower, upper)
    weights = {t[0][0]: float(v) for t, v in zip(model.terms, model.coefficients[1:])}
    offset = float(model.coefficients[0]) - sum(
        weight * model.centers[i] for i, weight in weights.items()
    )
    # measured in the leading input, whose weight is then 1
    unit = weights[leading]
    products = [_Product(None, (_Factor(names[leading]),))]
    products += [
        _Product(weight / unit, (_Factor(names[index]),))
        for index, weight in weights.items()
        if index != leading
    ]
    low = None if lower is None else (lower - offset) / unit
    high = None if upper is None else (upper - offset) / unit
    if unit < 0:
        low, high = high, low
    return _Condition(products, low, high)


def _search_steps(model: _Model, inputs: int, trials: int) -> list[str]:
    """What a formula's terms were chosen from, and how."""
    if model.scaling:
        part = "factor"
        chosen_from = f"Take the {inputs} inputs that are always above zero, each a candidate factor of a scaling law, fitted in logarithms."
    else:
        part = "term"
        chosen_from = f"Make {model.candidates} candidate terms from the {inputs} inputs: each one, its square, and the product of each pair."
    return [
        chosen_from,
        f"Add one {part} at a time, the one explaining most of what is left over the {trials} trials, while it adds at least {_MIN_GAIN:.1%} and beats chance (a {_CHANCE:.0%} risk), up to {MAX_TERMS}.",
    ]


_UNSEEN = f"Check on unseen trials: search {_FOLDS} more times, each leaving out a different part of the trials, and predict that part."


def _effects(
    model: _Model, names: Sequence[str], inputs: Numbers
) -> tuple[list[InputEffect], int]:
    """What each input of the formula does, the strongest first, and the index of that one."""
    typical = inputs.mean(axis=0)

    def at(index: int, value: float) -> float:
        point = typical.copy()
        point[index] = value
        return float(model.predict(point[None, :])[0])

    found: list[tuple[int, float, float, float]] = []
    for index in model.used():
        low, high = (float(v) for v in np.quantile(inputs[:, index], (0.1, 0.9)))
        found.append((index, low, high, at(index, high) - at(index, low)))
    found.sort(key=lambda item: -abs(item[3]))
    leading, low, high, effect = found[0]
    step = 1e-6 * (float(inputs[:, leading].std()) or 1.0)
    slope = (
        at(leading, typical[leading] + step) - at(leading, typical[leading] - step)
    ) / (2 * step)
    # a leading input that turns back on itself has no steady rate to trade at
    steady = slope != 0 and abs(slope * (high - low) - effect) <= 0.25 * abs(effect)
    return (
        [
            InputEffect(
                input=names[index],
                low=low,
                high=high,
                effect=effect,
                matches=effect / slope if steady and index != leading else None,
            )
            for index, low, high, effect in found
        ],
        leading,
    )


def _rule(
    model: _Model,
    names: Sequence[str],
    outcome: str,
    inputs: Numbers,
    y: Numbers,
    predicted: Numbers,
    nominal: Sequence[float] | None,
) -> tuple[Rule, int]:
    effects, leading = _effects(model, names, inputs)
    nominal_predicted = None
    if nominal is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            value = float(
                model.predict(np.asarray(nominal, dtype=np.float64)[None, :])[0]
            )
        nominal_predicted = value if np.isfinite(value) else None
    formula = _formula(model, names)
    pieces = _tex(formula)
    pieces[0] = rf"{tex_name(outcome)} \approx {pieces[0]}"
    rule = Rule(
        equation=_plain(formula),
        tex=pieces,
        scaling=model.scaling,
        explained=_share(y, predicted),
        steps=[
            _step(names, term, explained)
            for term, explained in zip(model.terms, model.explained_after)
        ],
        effects=effects,
        interactions=[
            (names[term[0][0]], names[term[1][0]])
            for term in model.terms
            if len(term) == 2
        ],
        measured=y.tolist(),
        predicted=predicted.tolist(),
        nominal_predicted=nominal_predicted,
    )
    return rule, leading


def _within(
    values: Numbers, lower: float | None, upper: float | None
) -> NDArray[np.bool_]:
    inside = np.ones(values.shape, dtype=bool)
    if lower is not None:
        inside &= values >= lower
    if upper is not None:
        inside &= values <= upper
    return inside


def _judged(
    condition: _Condition, verdicts: NDArray[np.bool_], actual: NDArray[np.bool_]
) -> PassRule:
    passing = int(actual.sum())
    return PassRule(
        condition=condition.plain(),
        tex=condition.tex(),
        right=int(np.sum(verdicts == actual)),
        trials=actual.size,
        guessing=max(passing, actual.size - passing),
    )


def find_rule(
    inputs: ArrayLike,
    names: Sequence[str],
    values: ArrayLike,
    *,
    outcome: str = "y",
    lower: float | None = None,
    upper: float | None = None,
    nominal: Sequence[float] | None = None,
) -> Rule | None:
    """A formula for a number over as many inputs as it takes, a sum or a scaling law, whichever does better on trials held out. A scaling law is looked for when the number is always above zero, over the inputs that are.

    Args:
        inputs: A column for each input and a row for each trial. All of it has to be finite.
        names: The inputs' names.
        values: The outcome of each trial, all finite.
        outcome: The outcome's name, which the TeX of the formula starts with.
        lower: The outcome's lower limit, for a pass rule.
        upper: Its upper limit.
        nominal: Each input's value in the nominal trial, to say what the formula makes of it.

    Returns:
        The rule, or `None` with fewer than `MIN_TRIALS` trials, when no input explains more than chance would, or when the formula does not hold up on trials held out.

    """
    across = np.asarray(inputs, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if len(y) < MIN_TRIALS or across.shape[1] == 0:
        return None
    model = _fit(across, y, False)
    predicted = _held_out(across, y, False)
    inputs_searched = across.shape[1]
    compared = "Skip the scaling law, since the outcome is not always above zero."
    if np.all(y > 0):
        # an input that is ever zero or less has no place in a scaling law, so it is held still
        above = np.all(across > 0, axis=0)
        positive = np.where(above, across, 1.0)
        law = _fit(positive, y, True)
        compared = "Compare with a scaling law: no input helped it."
        if law.terms:
            of_law = _held_out(positive, y, True)
            of_sum, share = _share(y, predicted), _share(y, of_law)
            lead = share - of_sum
            if (
                not model.terms
                or lead > _BETTER_BY
                or (lead > -_BETTER_BY and len(law.terms) < len(model.terms))
            ):
                kept = (
                    "so keep the law"
                    if lead > _BETTER_BY or not model.terms
                    else "about as much, so keep the law for having fewer terms"
                )
                compared = f"Compare with a sum: on unseen trials it explains {of_sum:.1%} and the law {share:.1%}, {kept}."
                model, predicted = law, of_law
                inputs_searched = int(above.sum())
            else:
                kept = (
                    "about as much, so keep the sum for being easier to read"
                    if lead > -_BETTER_BY
                    else "so keep the sum"
                )
                compared = f"Compare with a scaling law: on unseen trials it explains {share:.1%} and the sum {of_sum:.1%}, {kept}."
    if not model.terms or _share(y, predicted) < _MIN_HELD_OUT:
        return None
    rule, leading = _rule(model, names, outcome, across, y, predicted, nominal)
    method = [*_search_steps(model, inputs_searched, len(y)), compared, _UNSEEN]
    if lower is None and upper is None:
        return rule.model_copy(update={"method": method})
    judged = _judged(
        _condition(model, names, leading, lower, upper),
        _within(predicted, lower, upper),
        _within(y, lower, upper),
    )
    method.append(
        "Set the formula at the limits and solve for the inputs, where its shape allows, to get the pass condition."
    )
    return rule.model_copy(update={"pass_rule": judged, "method": method})


def _threshold(score: Numbers, passed: NDArray[np.bool_]) -> float:
    """The score above which calling a trial a pass gets the most of them right."""
    order = np.argsort(score, kind="stable")
    ranked, verdicts = score[order], passed[order]
    # right when the first k are called failures and the rest passes
    right = np.concatenate(([0], np.cumsum(~verdicts))) + np.concatenate(
        (np.cumsum(verdicts[::-1])[::-1], [0])
    )
    between = np.concatenate(
        ([ranked[0] - 1e-9], (ranked[:-1] + ranked[1:]) / 2, [ranked[-1] + 1e-9])
    )
    return float(between[int(np.argmax(right))])


def find_pass_rule(
    inputs: ArrayLike,
    names: Sequence[str],
    passed: ArrayLike,
    *,
    nominal: Sequence[float] | None = None,
) -> Rule | None:
    """A formula for a pass or fail, and the score it divides them at. The formula is a sum fitted to 1 for a pass and 0 for a fail.

    Args:
        inputs: A column for each input and a row for each trial. All of it has to be finite.
        names: The inputs' names.
        passed: Whether each trial passed.
        nominal: Each input's value in the nominal trial.

    Returns:
        The rule, whose `pass_rule` says where trials pass, or `None` with fewer than `MIN_TRIALS` trials, when no input explains more than chance would, or when the rule does no better than guessing on trials held out.

    """
    across = np.asarray(inputs, dtype=np.float64)
    verdicts = np.asarray(passed, dtype=bool)
    y = verdicts.astype(np.float64)
    if len(y) < MIN_TRIALS or across.shape[1] == 0:
        return None
    model = _fit(across, y, False)
    if not model.terms:
        return None
    predicted = np.empty(len(y))
    called = np.empty(len(y), dtype=bool)
    for held in _folds(len(y)):
        kept = np.setdiff1d(np.arange(len(y)), held)
        part = _fit(across[kept], y[kept], False)
        predicted[held] = part.predict(across[held])
        called[held] = predicted[held] > _threshold(
            part.predict(across[kept]), verdicts[kept]
        )
    rule, leading = _rule(model, names, "score", across, y, predicted, nominal)
    divide = _threshold(model.predict(across), verdicts)
    judged = _judged(_condition(model, names, leading, divide, None), called, verdicts)
    needed = max(_MIN_BETTER, _MIN_BETTER_SHARE * len(y))
    if judged.right - judged.guessing < needed:
        return None
    method = [
        "Score each trial 1 for a pass and 0 for a fail.",
        *_search_steps(model, across.shape[1], len(y)),
        _UNSEEN,
        "Call a trial a pass when its score is above the value that gets the most trials right.",
    ]
    return rule.model_copy(
        update={
            "pass_rule": judged.model_copy(update={"threshold": divide}),
            "method": method,
        }
    )
