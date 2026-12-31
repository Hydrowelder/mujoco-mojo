# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A player run by a small neural net, whose weights are design variables that an optimization can search."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import PrivateAttr, field_validator

import mujoco_mojo as mojo

from .bar import Bar
from .controller import Controller
from .meta import US, BarPos, Play, TableDimension

INPUT_NAMES = ("ahead", "offset", "ball_vx", "ball_vy", "ball_y", "bar_x")
"""What the net sees for each bar, in the order of its inputs."""

OUTPUT_NAMES = ("slide", "swing")
"""What the net chooses for each bar, in the order of its outputs."""

N_INPUT = len(INPUT_NAMES)
N_HIDDEN = 6
N_OUTPUT = len(OUTPUT_NAMES)
# each neuron has a weight for each of its inputs, and a bias
HIDDEN_SIZE = (N_INPUT + 1) * N_HIDDEN
N_WEIGHTS = HIDDEN_SIZE + (N_HIDDEN + 1) * N_OUTPUT

HIDDEN_CATEGORY = "hidden_layer"
OUTPUT_CATEGORY = "output_layer"

WEIGHT_NAMES = tuple(
    [
        f"hidden_{j}_{'bias' if source is None else f'from_{source}'}"
        for j in range(N_HIDDEN)
        for source in (*INPUT_NAMES, None)
    ]
    + [
        f"{output}_{'bias' if source is None else f'from_hidden_{source}'}"
        for output in OUTPUT_NAMES
        for source in (*range(N_HIDDEN), None)
    ]
)
"""The name of each weight, in the order `forward` reads them: a neuron's weights from each of its inputs, then its bias, neuron by neuron, the hidden layer's first."""

WEIGHT_REACH = 3.0
"""How far either way from its starting value a weight is searched."""

DECIDE_PERIOD = 20 * US.ms
"""How often the net chooses where its bars should go."""

# distances and speeds are divided by these, which keeps the inputs near -1 to 1
LENGTH_SCALE = TableDimension.LENGTH / 2
WIDTH_SCALE = TableDimension.WIDTH / 4
SPEED_SCALE = 40 * US["inch/s"]


def forward(weights: Sequence[float] | np.ndarray, inputs: np.ndarray) -> np.ndarray:
    """Runs the net on a row of `N_INPUT` values for each bar, giving a row of `N_OUTPUT` values from -1 to 1 for each."""
    flat = np.asarray(weights)
    hidden_layer = flat[:HIDDEN_SIZE].reshape(N_HIDDEN, N_INPUT + 1)
    output_layer = flat[HIDDEN_SIZE:].reshape(N_OUTPUT, N_HIDDEN + 1)
    hidden = np.tanh(inputs @ hidden_layer[:, :-1].T + hidden_layer[:, -1])
    return np.tanh(hidden @ output_layer[:, :-1].T + output_layer[:, -1])


def design_weights(
    mojo_model: mojo.MojoModel, path: Path | None, reach: float = WEIGHT_REACH
) -> list[float]:
    """Registers the net's weights as design variables and returns their values. Each starts from its value in `path`, a file of weights that training or fitting wrote, or from zero without one, and is searched up to `reach` either way."""
    start = json.loads(Path(path).read_text()) if path else None
    values = []
    for i, name in enumerate(WEIGHT_NAMES):
        center = 0.0 if start is None else float(start[name])
        # centered on the start, since cma-es begins in the middle of the bounds
        value = mojo_model.sample_design(
            mojo.DesignFloat(
                name=mojo.ValueName(name),
                stored_value=center,
                low=center - reach,
                high=center + reach,
                category=HIDDEN_CATEGORY if i < HIDDEN_SIZE else OUTPUT_CATEGORY,
            ),
            # a search sets every weight, so a line for each would only fill the log
            warn=False,
        )
        values.append(float(np.squeeze(value)))
    return values


def weights_to_file(weights: Sequence[float] | np.ndarray, path: Path) -> Path:
    """Writes `weights` as `design_weights` reads them, and returns `path`."""
    path.write_text(json.dumps(dict(zip(WEIGHT_NAMES, map(float, weights))), indent=4))
    return path


class NeuralController(Controller):
    """A player whose bars are each moved by the same small net. For every bar the net sees where the ball is and how it moves relative to that bar, and chooses how far to slide and how far to swing. Its commands are held to the same speeds as the scripted player's."""

    weights: list[float]
    """The net's `N_WEIGHTS` weights and biases, the hidden layer's first."""

    _decided: tuple[int, dict[BarPos, tuple[float, float]]] = PrivateAttr(
        default=(-1, {})
    )
    """Which `DECIDE_PERIOD` of the run the net last chose in, and the position and angle it chose for each bar. One attribute, since a private one is slow to read and every servo asks."""

    @field_validator("weights")
    @classmethod
    def count_weights(cls, weights: list[float]) -> list[float]:
        """Checks that there is one weight for each of the net's parameters."""
        if len(weights) != N_WEIGHTS:
            raise ValueError(f"The net has {N_WEIGHTS} weights, not {len(weights)}")
        return weights

    @property
    def flip(self) -> int:
        """Yellow's end is black's turned half way round, so flipping both axes lets one net play either side."""
        return -self.side.sign

    def slide_target(self, bar: Bar, state: mojo.MjState) -> float:
        """Where the net wants the bar to be along its axis."""
        return self.decide(state)[bar.pos][0]

    def rotate_target(self, bar: Bar, state: mojo.MjState) -> float:
        """The angle the net wants the bar turned to."""
        return self.decide(state)[bar.pos][1]

    def decide(self, state: mojo.MjState) -> dict[BarPos, tuple[float, float]]:
        """The position and angle each bar should be at, chosen again once every `DECIDE_PERIOD`."""
        # the slack covers the rounding of the simulation clock
        decision = int(state.data.time / DECIDE_PERIOD + 1e-6)
        last, targets = self._decided
        if decision != last:
            targets = self._choose(state)
            self._decided = (decision, targets)
        return targets

    def _choose(self, state: mojo.MjState) -> dict[BarPos, tuple[float, float]]:
        inputs, slid = self.observe(state)
        return {
            bar.pos: self.targets_from(bar, at, float(slide), float(swing))
            for bar, at, (slide, swing) in zip(
                self.bars, slid, forward(self.weights, inputs)
            )
        }

    def observe(self, state: mojo.MjState) -> tuple[np.ndarray, list[float]]:
        """What the net sees for each of the bars, a row of `N_INPUT` values each, and where each bar is along its axis."""
        x, y = self.ball.body.rt_pos(state)[:2]
        vx, vy = self.ball.body.rt_lin_vel(state)[:2]
        slid = [float(bar.slide.rt_qpos(state)[0]) for bar in self.bars]

        flip = self.flip
        # a figure is lined up with where the ball will be by the time a command reaches it, as the scripted player does
        arrives = y + vy * Play.LEAD
        inputs = np.array(
            [
                (
                    self.ahead(bar, x) / LENGTH_SCALE,
                    flip * (self.level_with(bar, at, arrives) - at) / WIDTH_SCALE,
                    flip * vx / SPEED_SCALE,
                    flip * vy / SPEED_SCALE,
                    flip * y / (TableDimension.WIDTH / 2),
                    flip * bar.x / LENGTH_SCALE,
                )
                for bar, at in zip(self.bars, slid)
            ]
        )
        return inputs, slid

    def targets_from(
        self, bar: Bar, at: float, slide: float, swing: float
    ) -> tuple[float, float]:
        """The position and angle a bar is sent to, from the net's two outputs for it and where the bar is now."""
        position = at + self.flip * slide * WIDTH_SCALE
        return (
            max(-bar.travel, min(bar.travel, position)),
            self.side.sign * swing * Play.READY_ANGLE,
        )

    def outputs_for(
        self, at: float, position: float, angle: float
    ) -> tuple[float, float]:
        """The two outputs that would send a bar that is at `at` to `position` and `angle`, which is `targets_from` the other way round, held to the range the net can give."""
        slide = self.flip * (position - at) / WIDTH_SCALE
        swing = angle / (self.side.sign * Play.READY_ANGLE)
        return max(-1.0, min(1.0, slide)), max(-1.0, min(1.0, swing))

    def level_with(self, bar: Bar, slid: float, y: float) -> float:
        """Where the bar would be along its axis with a figure level with the ball, taking the figure that gets closest with the least sliding."""
        options = []
        for figure in bar.players:
            slide = max(-bar.travel, min(bar.travel, y - figure.y))
            # rounded so that figures which both reach are told apart by the sliding
            miss = round(abs(y - (figure.y + slide)), 6)
            options.append((miss, abs(slide - slid), slide))
        return min(options)[2]
