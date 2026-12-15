import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from clank.ai import EpisodeReset, Policy
from clank.kinematics import Kinematics
from clank.metal import Envelope, Robot
from clank.trajectory import DT, WORKSPACE_SLACK_M, Plan, Row, plan
from clank.types import HORIZON, HZ, RTC, Hold, JointChunk, JointState, PoseChunk

CONTROL_HZ = 100
FOLLOW_LIMIT_RAD = 0.5
FOLLOW_PATIENCE_S = 0.5


@dataclass(frozen=True)
class Answer:
    plan: Plan
    chunks: Mapping[str, PoseChunk | JointChunk]
    arrived: float
    ready: float
    holding: bool


def predict(
    policy: Policy,
    request: RTC,
    seed: Row,
    kinematics: Mapping[str, Kinematics],
    envelopes: Mapping[str, Envelope],
) -> Answer:
    reply = policy.infer(request)
    arrived = time.monotonic()
    if isinstance(reply, Hold):
        chunks = {
            side: JointChunk(reply.first_tick, np.tile(command.q, (HORIZON, 1)), np.full(HORIZON, command.grip))
            for side, command in seed.items()
        }
    else:
        chunks = reply
    prepared = plan(request.first_tick, seed, chunks, kinematics, envelopes)
    return Answer(prepared, chunks, arrived, time.monotonic(), isinstance(reply, Hold))


def substeps(tick: int) -> int:
    return round(tick * CONTROL_HZ / HZ) - round((tick - 1) * CONTROL_HZ / HZ)


def sleep_until(when: float) -> None:
    while (remaining := when - time.monotonic()) > 0.0003:
        time.sleep(0.8 * remaining)
    if remaining > 0:
        time.sleep(remaining)


class Controller:
    def __init__(
        self,
        robots: Mapping[str, Robot],
        kinematics: Mapping[str, Kinematics],
        envelopes: Mapping[str, Envelope],
    ) -> None:
        self.robots = robots
        self.kinematics = kinematics
        self.envelopes = envelopes
        self.sent: dict[str, JointState] = {}
        self.trailing: dict[str, float] = {}
        self.sent = self.read()

    def read(self) -> dict[str, JointState]:
        readings = {}
        now = time.monotonic()
        for side, robot in self.robots.items():
            state = readings[side] = robot.read()
            self.kinematics[side].require_limits(state.q)
            if not 0 <= state.grip <= 1:
                raise ValueError(f"invalid measured {side} gripper aperture")
            if side not in self.sent:
                self.envelopes[side].require_inside(self.kinematics[side].fk(state.q), f"the {side} tool at startup")
                continue
            error = float(np.max(np.abs(state.q - self.sent[side].q)))
            if error <= FOLLOW_LIMIT_RAD:
                self.trailing.pop(side, None)
            elif now - self.trailing.setdefault(side, now) > FOLLOW_PATIENCE_S:
                raise RuntimeError(f"the {side} arm is {np.degrees(error):.0f} deg behind its command")
        return readings

    def send(self, start: Row, end: Row, fraction: float, due: float) -> None:
        targets = {}
        earliest = due
        for side, new in end.items():
            old = start[side]
            q = new.q.copy() if fraction == 1 else old.q + fraction * (new.q - old.q)
            grip = new.grip if fraction == 1 else old.grip + fraction * (new.grip - old.grip)
            safety = self.envelopes[side]
            safety.require_inside(self.kinematics[side].fk(q), f"the {side} commanded tool", WORKSPACE_SLACK_M)
            last = self.sent[side]
            earliest = max(earliest, last.t + safety.travel_s(last.q, q))
            targets[side] = (q, grip)
        if earliest >= due + DT:
            raise EpisodeReset("cannot meet the command clock within joint speed limits")
        sleep_until(earliest)
        if time.monotonic() >= due + DT:
            raise EpisodeReset("missed a control tick")
        for side, (q, grip) in targets.items():
            self.robots[side].command(q, grip)
            self.sent[side] = JointState(time.monotonic(), q, grip)

    def hold(self) -> None:
        for side, last in self.sent.items():
            self.robots[side].command(last.q.copy(), last.grip)
            self.sent[side] = JointState(time.monotonic(), last.q, last.grip)
