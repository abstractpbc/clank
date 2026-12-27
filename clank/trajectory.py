from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from clank.kinematics import Kinematics
from clank.metal.safety import Envelope
from clank.poses import rigid
from clank.types import (
    FRAME_OFFSETS,
    HORIZON,
    HZ,
    MAX_LEAD,
    RTC,
    JointChunk,
    JointState,
    Observation,
    PoseChunk,
)

DT = 1.0 / HZ
DISPATCH_MARGIN_S = 0.002
COMMAND_FILTER_HZ = 5.0
FILTER_SHARE = 1.0 - np.exp(-2.0 * np.pi * COMMAND_FILTER_HZ * DT)
PLAN_LEAD_LIMIT_RAD = 1.0
WORKSPACE_SLACK_M = 0.01


@dataclass(frozen=True)
class Command:
    q: npt.NDArray[np.float64]
    grip: float
    pose: npt.NDArray[np.float64]
    reference: npt.NDArray[np.float64]
    stage1: npt.NDArray[np.float64]
    clamped: bool = False
    slowed: bool = False


type Row = Mapping[str, Command]


@dataclass(frozen=True)
class Plan:
    first_tick: int
    rows: tuple[Row, ...]


def _frozen(values: list) -> npt.NDArray[np.float64]:
    result = np.array(values, dtype=np.float64)
    result.setflags(write=False)
    return result


def _validate(side: str, chunk: PoseChunk | JointChunk, first_tick: int, joints: int) -> None:
    if type(chunk.first_tick) is not int or chunk.first_tick != first_tick:
        raise ValueError(f"{side} starts at tick {chunk.first_tick}, expected {first_tick}")
    if (
        chunk.grip.dtype.kind not in "fiu"
        or chunk.grip.shape != (HORIZON,)
        or not np.all((0 <= chunk.grip) & (chunk.grip <= 1))
    ):
        raise ValueError(f"{side} needs {HORIZON} gripper targets in [0, 1]")
    if isinstance(chunk, PoseChunk):
        if chunk.T_base_tcp.shape != (HORIZON, 4, 4):
            raise ValueError(f"{side} needs {HORIZON} tool poses")
        for pose in chunk.T_base_tcp:
            rigid(pose, side)
    elif chunk.q.dtype.kind not in "fiu" or chunk.q.shape != (HORIZON, joints) or not np.isfinite(chunk.q).all():
        raise ValueError(f"{side} needs {HORIZON} rows of {joints} finite joint targets")


def _command(
    side: str,
    previous: Command,
    chunk: PoseChunk | JointChunk,
    index: int,
    arm: Kinematics,
    safety: Envelope,
) -> Command:
    grip = float(chunk.grip[index])
    if isinstance(chunk, PoseChunk):
        return follow_pose(side, previous, chunk.T_base_tcp[index], grip, arm, safety)
    sent = np.array(chunk.q[index], dtype=np.float64)
    if safety.travel_s(previous.q, sent) > DT + 1e-9:
        raise ValueError(f"the {side} recording exceeds the speed limit at tick {chunk.first_tick + index}")
    arm.require_limits(sent)
    pose = arm.fk(sent)
    safety.require_inside(pose, f"the {side} commanded tool", WORKSPACE_SLACK_M)
    return Command(sent, grip, pose, sent, sent)


def follow_pose(
    side: str,
    previous: Command,
    pose: npt.NDArray[np.float64],
    grip: float,
    arm: Kinematics,
    safety: Envelope,
) -> Command:
    target, clamped = safety.inside(pose)
    if np.array_equal(target, previous.pose):
        return Command(previous.q, grip, previous.pose, previous.q, previous.q, clamped)
    wanted = arm.ik_step(previous.q, target, DT)
    if not np.isfinite(wanted).all() or np.any(np.abs(wanted - previous.q) > PLAN_LEAD_LIMIT_RAD):
        raise RuntimeError(f"the {side} IK step is invalid or exceeds {PLAN_LEAD_LIMIT_RAD:g} rad")
    reference, slowed = safety.step(previous.reference, wanted, DT - DISPATCH_MARGIN_S)
    stage1 = previous.stage1 + FILTER_SHARE * (reference - previous.stage1)
    sent, limited = safety.step(
        previous.q, previous.q + FILTER_SHARE * (stage1 - previous.q), DT - DISPATCH_MARGIN_S
    )
    arm.require_limits(sent)
    reached = arm.fk(sent)
    safety.require_inside(reached, f"the {side} commanded tool", WORKSPACE_SLACK_M)
    return Command(sent, grip, reached, reference, stage1, clamped, slowed or limited)


def plan(
    first_tick: int,
    seed: Row,
    chunks: Mapping[str, PoseChunk | JointChunk],
    kinematics: Mapping[str, Kinematics],
    envelopes: Mapping[str, Envelope],
) -> Plan:
    if chunks.keys() != seed.keys():
        raise ValueError(f"expected arms {sorted(seed)}, got {sorted(chunks)}")
    for side, chunk in chunks.items():
        _validate(side, chunk, first_tick, len(seed[side].q))
    rows = []
    previous = seed
    for i in range(HORIZON):
        previous = {
            side: _command(side, previous[side], chunk, i, kinematics[side], envelopes[side])
            for side, chunk in chunks.items()
        }
        rows.append(previous)
    return Plan(first_tick, tuple(rows))


class CommandQueue:
    def __init__(
        self,
        measured: Mapping[str, JointState],
        kinematics: Mapping[str, Kinematics],
        envelopes: Mapping[str, Envelope],
        lead: int = MAX_LEAD,
    ) -> None:
        if type(lead) is not int or not 1 <= lead <= MAX_LEAD:
            raise ValueError(f"rtc lead must be 1 to {MAX_LEAD} ticks")
        if not measured or measured.keys() != kinematics.keys() or measured.keys() != envelopes.keys():
            raise ValueError("expected measurements, kinematics and limits for the same arms")
        initial = {}
        for side, state in measured.items():
            q = state.q.copy()
            kinematics[side].require_limits(q)
            if not 0 <= state.grip <= 1:
                raise ValueError(f"invalid measured {side} grip")
            pose = kinematics[side].fk(q)
            envelopes[side].require_inside(pose, f"the {side} tool at episode start")
            initial[side] = Command(q, state.grip, pose, q, q)
        self.current: Row = initial
        self.tick = 0
        self.lead = lead
        self._rows: deque[Row] = deque([initial] * lead)

    @property
    def seed(self) -> Row:
        return self._rows[-1] if self._rows else self.current

    @property
    def next_row(self) -> Row | None:
        return self._rows[0] if self._rows else None

    def request(self, prompt: str, observations: tuple[Observation, ...]) -> RTC:
        if len(self._rows) != self.lead or self.tick % HORIZON:
            raise RuntimeError(f"cannot commit {len(self._rows)} rows at tick {self.tick}")
        expected = (0,) if not self.tick else tuple(self.tick - HORIZON + offset for offset in FRAME_OFFSETS)
        if tuple(o.tick for o in observations) != expected:
            raise ValueError(f"expected captures at ticks {expected}")
        if any(o.states.keys() != self.current.keys() or o.poses.keys() != self.current.keys() for o in observations):
            raise ValueError("observations must cover the scheduled arms")
        committed = {
            side: PoseChunk(
                self.tick + 1,
                _frozen([row[side].pose for row in self._rows]),
                _frozen([row[side].grip for row in self._rows]),
            )
            for side in self.current
        }
        return RTC(prompt, observations, MappingProxyType(committed))

    def append(self, new: Plan) -> None:
        due = self.tick + len(self._rows) + 1
        if new.first_tick != due or len(new.rows) != HORIZON or len(self._rows) > self.lead:
            raise ValueError(f"expected {HORIZON} new commands at tick {due}, got {len(new.rows)} at {new.first_tick}")
        if any(row.keys() != self.current.keys() for row in new.rows):
            raise ValueError("a command is missing or has unexpected arms")
        self._rows.extend(new.rows)

    def advance(self) -> None:
        self.current = self._rows.popleft()
        self.tick += 1
