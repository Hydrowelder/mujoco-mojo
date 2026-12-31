# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for choosing how each side of the foosball example plays, and for its neural player."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

import mujoco_mojo as mojo
from mujoco_mojo.examples.foosball.controller import Controller

# from mujoco_mojo.examples.foosball.imitate import fit
from mujoco_mojo.examples.foosball.meta import Algorithm, Side
from mujoco_mojo.examples.foosball.neural import (
    HIDDEN_CATEGORY,
    N_WEIGHTS,
    OUTPUT_CATEGORY,
    WEIGHT_NAMES,
    NeuralController,
    weights_to_file,
)
from mujoco_mojo.examples.foosball.result import (
    CONCEDED_POINTS,
    OWN_SHOT_POINTS,
    SHOT_POINTS,
    Result,
)
from mujoco_mojo.examples.foosball.simulation import Game, generate, runtime
from mujoco_mojo.examples.foosball.table import GoalMouth
from mujoco_mojo.stochas import NamedValueDict
from mujoco_mojo.utils.runner import Trial
from mujoco_mojo.utils.statusing import Completion


def new_model(trial_num: int = 0) -> mojo.MojoModel:
    return mojo.MojoModel().with_seed(seed=0).with_trial_num(trial_num)


def test_both_sides_are_scripted_unless_asked_otherwise() -> None:
    mojo_model = generate(new_model())

    controllers = mojo_model.get_user_data(Game).controllers
    assert [type(c) for c in controllers] == [Controller, Controller]
    assert not mojo_model.design


def test_a_side_can_be_neural_and_its_weights_are_design_variables() -> None:
    mojo_model = generate(new_model(), yellow=Algorithm.NEURAL)

    black, yellow = mojo_model.get_user_data(Game).controllers
    assert type(black) is Controller
    assert isinstance(yellow, NeuralController)
    assert yellow.side is Side.YELLOW
    assert len(mojo_model.design) == N_WEIGHTS == len(yellow.weights)
    # the saved model keeps what the subclass adds
    saved = json.loads(mojo_model.model_dump_json())
    assert len(saved["user_data"]["controllers"][1]["weights"]) == N_WEIGHTS


def test_each_weight_is_named_for_its_layer_and_place() -> None:
    design = generate(new_model(), black=Algorithm.NEURAL).design

    assert len(set(WEIGHT_NAMES)) == N_WEIGHTS
    assert list(design) == list(WEIGHT_NAMES)
    assert design["hidden_0_from_ahead"].category == HIDDEN_CATEGORY
    assert design["hidden_5_bias"].category == HIDDEN_CATEGORY
    assert design["slide_from_hidden_3"].category == OUTPUT_CATEGORY
    assert design["swing_bias"].category == OUTPUT_CATEGORY


def serve_of(mojo_model: mojo.MojoModel) -> tuple[Side, Any]:
    """The side serving and the velocity the ball is served with."""
    keys = mojo_model.mjcf.keyframes[0].keys
    (serving,) = [key for key in keys if key.initial]
    side = Side(str(serving.name).removesuffix("_serving"))
    (state,) = serving.states
    assert isinstance(state, mojo.FreeBodyState)
    return side, state.linear_velocity


def test_the_nominal_game_is_served_by_black_and_the_others_by_either_side() -> None:
    assert serve_of(generate(new_model(0)))[0] is Side.BLACK

    servers = {serve_of(generate(new_model(n)))[0] for n in range(1, 41)}
    assert servers == {Side.BLACK, Side.YELLOW}


def test_trials_in_a_serve_group_play_the_same_serve() -> None:
    def served(trial_num: int) -> tuple[Side, Any]:
        return serve_of(generate(new_model(trial_num), serve_group=4))

    side, velocity = served(1)
    for trial_num in (0, 2, 3, 4):
        other_side, other_velocity = served(trial_num)
        assert other_side is side
        np.testing.assert_allclose(other_velocity, velocity)
    # the next groups draw serves of their own
    assert any(not np.allclose(served(n)[1], velocity) for n in range(5, 5 + 4 * 6, 4))


def test_a_goal_against_costs_more_than_a_goal_for_earns() -> None:
    assert Result(scored_on=Side.YELLOW).score_for(Side.BLACK) == 1.0
    assert Result(scored_on=Side.BLACK).score_for(Side.BLACK) == -CONCEDED_POINTS < -1.0


def goal_at(time: float, scored_on: Side) -> Result:
    return Result(scored_on=scored_on, goal_time=time, length=10.0)


def test_a_quick_goal_is_worth_more_and_a_quick_one_against_costs_more() -> None:
    assert goal_at(1.0, Side.YELLOW).score_for(Side.BLACK) > goal_at(
        9.0, Side.YELLOW
    ).score_for(Side.BLACK)
    assert goal_at(1.0, Side.BLACK).score_for(Side.BLACK) < goal_at(
        9.0, Side.BLACK
    ).score_for(Side.BLACK)


def test_losing_early_never_beats_losing_late_or_winning() -> None:
    for time in np.linspace(0.0, 10.0, 11):
        lost = goal_at(float(time), Side.BLACK).score_for(Side.BLACK)
        won = goal_at(float(time), Side.YELLOW).score_for(Side.BLACK)
        assert lost < 0.0 < won
        assert lost <= goal_at(10.0, Side.BLACK).score_for(Side.BLACK)


def test_a_game_without_a_goal_is_not_scaled_by_time() -> None:
    assert Result(goal_time=None, length=10.0).score_for(Side.BLACK) == 0.0


def test_shots_at_the_other_goal_earn_and_shots_at_your_own_cost() -> None:
    shots = Result(shots_at={Side.BLACK: 0.0, Side.YELLOW: 1.0})

    assert shots.score_for(Side.BLACK) == SHOT_POINTS
    assert shots.score_for(Side.YELLOW) == -OWN_SHOT_POINTS
    assert OWN_SHOT_POINTS > SHOT_POINTS


def test_goal_mouths_are_read_from_the_table() -> None:
    mojo_model = generate(new_model())
    state = mojo_model.mjcf.prep_for_sim()
    mouths = mojo_model.get_user_data(Game).table.goal_mouths(state)

    black, yellow = mouths[Side.BLACK], mouths[Side.YELLOW]
    assert black.through == yellow.through == 0
    assert black.along == yellow.along == 1
    assert black.center[0] > 0 > yellow.center[0]
    assert black.half_width == yellow.half_width > 0


def test_only_a_ball_headed_into_the_mouth_closes_on_the_goal() -> None:
    mouth = GoalMouth(center=(1.0, 0.0), through=0, along=1, half_width=0.1)
    ball = np.array([0.0, 0.0, 0.0])

    assert mouth.closing_speed(ball, np.array([2.0, 0.0, 0.0])) == 2.0
    # a ball aimed inside the mouth counts, and one aimed wide of it does not
    assert mouth.closing_speed(ball, np.array([2.0, 0.1, 0.0])) > 0.0
    assert mouth.closing_speed(ball, np.array([2.0, 0.5, 0.0])) == 0.0
    # away from the goal, or not moving toward it, is no shot
    assert mouth.closing_speed(ball, np.array([-2.0, 0.0, 0.0])) == 0.0
    assert mouth.closing_speed(ball, np.array([0.0, 2.0, 0.0])) == 0.0
    assert mouth.closing_speed(ball, np.zeros(3)) == 0.0


def test_weights_are_read_from_a_training_result(tmp_path: Path) -> None:
    trained = np.linspace(-1, 1, N_WEIGHTS)
    path = weights_to_file(trained, tmp_path / "final_weights.json")

    mojo_model = generate(new_model(), black=Algorithm.NEURAL, weights=path)

    black = mojo_model.get_user_data(Game).controllers[0]
    assert isinstance(black, NeuralController)
    np.testing.assert_allclose(black.weights, trained)


def test_what_the_net_is_sent_to_can_be_asked_for_by_its_outputs() -> None:
    net = generate(new_model(), black=Algorithm.NEURAL, yellow=Algorithm.NEURAL)
    for controller in net.get_user_data(Game).controllers:
        assert isinstance(controller, NeuralController)
        bar = controller.bars[0]
        position, angle = 0.4 * bar.travel, 0.3 * controller.side.sign
        slide, swing = controller.outputs_for(0.1 * bar.travel, position, angle)
        sent = controller.targets_from(bar, 0.1 * bar.travel, slide, swing)
        np.testing.assert_allclose(sent, (position, angle))


# off until work on the neural player resumes, since it trains a model
# def test_fitting_the_scripted_player_beats_always_giving_the_average() -> None:
#     fitted = fit(n_state=300, restarts=1)
#
#     assert fitted.error[0] < 0.85 * fitted.spread[0]
#     # the swing's output runs from -1 to 1, and is almost always cocked
#     assert fitted.error[1] < 0.5


def test_the_metrics_of_a_side_come_from_how_its_game_went() -> None:
    won = Result(scored_on=Side.YELLOW, mean_x=-0.5)
    won.shots_at[Side.YELLOW] = 1.5

    assert won.goals_for(Side.BLACK) == 1.0
    assert won.goals_against(Side.BLACK) == 0.0
    assert won.goals_against(Side.YELLOW) == 1.0
    # the ball spent its time at yellow's end, which is black's attack
    assert won.territory_for(Side.BLACK) == 0.5
    assert won.territory_for(Side.YELLOW) == -0.5


def test_where_the_ball_spent_its_time_is_not_part_of_the_score() -> None:
    assert Result(mean_x=-1.0).score_for(Side.BLACK) == 0.0
    assert Result(mean_x=1.0).score_for(Side.BLACK) == 0.0


def test_a_game_that_records_no_signals_still_has_its_metrics(
    tmp_path: Path,
) -> None:
    trial = Trial(
        trial_num=0,
        base_dir=tmp_path,
        xml_name="model.xml",
        model_config_name=None,
        padding_style="01d",
    )

    _, status, _ = trial.run(
        generator=generate,
        runtime=runtime,
        seed=0,
        overrides=NamedValueDict[Any](),
        args=[],
        kwargs={
            "video": False,
            "record_signals": False,
            "game_length": 0.1,
        },
    )

    metrics = {m.name: m for m in status.metrics}
    assert list(metrics) == [
        "goals_scored",
        "goals_conceded",
        "goal_difference",
        "shots_at_goal",
        "ball_territory",
    ]
    assert metrics["goal_difference"].value == 0.0
    assert metrics["goals_conceded"].direction is mojo.Direction.MINIMIZE
    assert metrics["ball_territory"].comment
    # the one limit is the requirement, which a game nobody won does not meet
    assert {r.name: r.passed for r in status.requirements} == {"goal_difference": False}
    assert not list(tmp_path.rglob("telemetry.parquet"))
    assert list(tmp_path.rglob("metrics.json"))


def test_a_game_can_be_cut_short(tmp_path: Path) -> None:
    trial = Trial(
        trial_num=0,
        base_dir=tmp_path,
        xml_name="model.xml",
        model_config_name=None,
        padding_style="01d",
    )

    _, status, state = trial.run(
        generator=generate,
        runtime=runtime,
        seed=0,
        overrides=NamedValueDict[Any](),
        args=[],
        kwargs={"black": Algorithm.NEURAL, "video": False, "game_length": 0.1},
    )

    # nobody won in a tenth of a second, which is the one requirement
    assert status.completion == Completion.FAILURE
    assert state is not None
    assert 0.1 <= state.data.time < 0.11

    # the ball and every bar are recorded
    (telemetry,) = tmp_path.rglob("telemetry.parquet")
    columns = pl.read_parquet(telemetry).columns
    assert any("ball" in c and "xpos" in c for c in columns)
    assert any("ball" in c and "xvelp" in c for c in columns)
    assert sum("bar_slide" in c for c in columns) == 8
    assert sum("bar_rotate" in c for c in columns) == 8
