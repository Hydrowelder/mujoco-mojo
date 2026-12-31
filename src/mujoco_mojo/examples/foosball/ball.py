# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The foosball ball."""

import logging
from typing import Self

import numpy as np

import mujoco_mojo as mojo

from .meta import US, BallDimension, Side, TableDimension

logger = logging.getLogger(__name__)


class Ball(mojo.UserData):
    """The ball and the body that carries it."""

    body: mojo.Body
    """The ball's body."""

    @classmethod
    def new(cls, mojo_model: mojo.MojoModel) -> Self:
        """Adds the ball to the table."""
        assert mojo_model.mjcf.worldbody

        starting_height = 2 * US.inch

        body = mojo.Body(
            name=mojo.BodyName("ball"),
            geoms=[
                mojo.GeomSphere(
                    name=mojo.GeomName("ball_geom"),
                    size=BallDimension.DIAMETER / 2,
                    rgba=mojo.utils.Color.RED_950.rgba,
                    # stiff and underdamped, since the default is critically damped and absorbs the whole impact
                    solref=np.array((0.006, 0.3)),
                    # keeps the floor's softer default from being averaged in
                    priority=1,
                )
            ],
            pose=mojo.PoseQuat(pos=np.array((0, 0, starting_height))),
            freejoints=[mojo.FreeJoint()],
        )

        mojo_model.mjcf.worldbody.bodies.append(body)

        # The ball is rolled in from the serving side's wall toward the other wall, at a slight
        # angle off straight across the table
        _angle_dist = None
        angle = None
        # --8<-- [start:redraw]
        for attempt in mojo_model.transaction(retry_on=ValueError):
            with attempt:
                angle = float(
                    attempt.sample_dist(
                        _angle_dist := mojo.NormalDistribution(
                            name=mojo.DistName("serve_angle"),
                            display_name="Serve Angle",
                            nominal=2.0,
                            mu=0.0,
                            sigma=4.0,
                            unit=US.degree,
                            category="initial_condition",
                        )
                    ).squeeze()
                )

                assert _angle_dist.unit
                if abs(angle / _angle_dist.unit) < 1:
                    raise ValueError("Angle was too small, retrying")
        # --8<-- [end:redraw]

        # starts one ball diameter in from the serving side's wall, at the middle of the table
        serve_y = TableDimension.WIDTH / 2 - TableDimension.THICKNESS / 2
        serve_y -= BallDimension.DIAMETER

        _mu = 20
        _low = _mu * 0.4
        _high = _mu * 1.6
        _sigma = _mu * 0.2
        serve_speed = float(
            mojo_model.sample_dist(
                _speed_dist := mojo.TruncatedNormalDistribution(
                    name=mojo.DistName("serve_speed"),
                    display_name="Serve Speed",
                    nominal=_mu,
                    mu=_mu,
                    sigma=_sigma,
                    low=_low,
                    high=_high,
                    unit=US["inch/s"],
                    category="initial_condition",
                )
            ).squeeze()
        )

        assert _speed_dist.unit and angle and _angle_dist and _angle_dist.unit
        logger.info(
            f"{_speed_dist.display_name}={serve_speed / _speed_dist.unit:.2f} {_speed_dist.unit}"
        )
        logger.info(
            f"{_angle_dist.display_name}={angle / _angle_dist.unit:.2f} {_angle_dist.unit}"
        )

        # either side may serve, so a player is not trained on one end's serve alone
        serving = Side(
            np.asarray(
                mojo_model.sample_dist(
                    mojo.CategoricalDistribution(
                        name=mojo.DistName("serving_side"),
                        display_name="Serving Side",
                        nominal=Side.BLACK,
                        choices={Side.BLACK: 0.5, Side.YELLOW: 0.5},
                        category="initial_condition",
                    )
                )
            ).item()
        )
        logger.info(f"Serving Side={serving}")

        assert body.name
        keys = []
        for server in Side:
            keys.append(
                mojo.Key(
                    name=mojo.KeyName(f"{server}_serving"),
                    initial=server is serving,
                    states=[
                        mojo.FreeBodyState(
                            body=body.name,
                            pose=mojo.PoseQuat(
                                pos=np.array(
                                    (0, server.sign * serve_y, starting_height)
                                )
                            ),
                            linear_velocity=serve_speed
                            * np.array(
                                (np.sin(angle), -server.sign * np.cos(angle), 0)
                            ),
                        )
                    ],
                )
            )
        mojo_model.mjcf.keyframes.append(mojo.Keyframe(keys=keys))
        return cls(body=body)
