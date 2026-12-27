import math
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import get_ident

import numpy as np
from scipy.spatial.transform import Rotation

from clank.control import Controller, substeps
from clank.poses import rigid
from clank.trajectory import DT, Command, follow_pose

SIDES = ("left", "right")
AXES = np.array(((0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
SLIP_M, SLIP_RAD = 0.05, 0.5
MAX_LEAD_RAD = 0.25
MAX_INPUT_GAP_MS = 180
MAX_INPUT_GAP = MAX_INPUT_GAP_MS / 1000
NEUTRAL = 0.1
POSITION_LIMIT = 20.0
ROTATION_TOLERANCE = 0.001
SQUEEZED = 0.5


@dataclass(frozen=True)
class Hand:
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]
    grip: float
    trigger: float
    clutch: int

    def __post_init__(self):
        if (
            len(self.position) != 3
            or len(self.orientation) != 4
            or any(not abs(p) <= POSITION_LIMIT for p in self.position)
            or not abs(math.fsum(x * x for x in self.orientation) - 1) <= ROTATION_TOLERANCE
            or not (0 <= self.grip <= 1 and 0 <= self.trigger <= 1)
            or type(self.clutch) is not int
            or not 0 <= self.clutch < 1 << 64
            or (self.grip >= SQUEEZED) != (self.clutch != 0)
        ):
            raise ValueError("invalid tracked hand")

    def neutral(self):
        return max(self.trigger, self.grip) < NEUTRAL


@dataclass(frozen=True)
class Interlocks:
    captured: float
    boot: str
    exclusive: bool
    powered: bool
    ready: bool
    watchdog: bool
    estop_clear: bool
    stopped: bool


class Clutch:
    def __init__(self):
        self.anchor = None
        self.trigger = None
        self.slipping = False

    def target(self, hand: Hand, tool: np.ndarray, grip: float, measured: np.ndarray):
        self.slipping = False
        if self.trigger is None and abs(1 - hand.trigger - grip) < 0.15:
            self.trigger = hand.trigger
        if self.trigger is not None and hand.trigger != self.trigger:
            grip = float(np.clip(grip + self.trigger - hand.trigger, 0.01, 0.99))
            self.trigger = hand.trigger
        if not hand.clutch:
            self.anchor = None
            return tool, grip
        turn = Rotation.from_quat(hand.orientation).as_matrix()
        if self.anchor is None or self.anchor[0] != hand.clutch:
            self.anchor = hand.clutch, np.array(hand.position), turn, measured.copy()
            return tool, grip
        key, start, initial, origin = self.anchor
        moved = AXES @ (hand.position - start)
        turned = AXES @ (turn @ initial.T) @ AXES.T
        ahead = origin[:3, 3] + moved - tool[:3, 3]
        delta = Rotation.from_matrix(turned @ origin[:3, :3] @ tool[:3, :3].T).as_rotvec()
        wide = np.linalg.norm(delta) / SLIP_RAD
        self.slipping = bool(np.abs(ahead).max() > SLIP_M or wide > 1)
        pose = tool.copy()
        pose[:3, 3] += np.clip(ahead, -SLIP_M, SLIP_M)
        pose[:3, :3] = Rotation.from_rotvec(delta / max(wide, 1)).as_matrix() @ tool[:3, :3]
        if self.slipping:
            origin = pose.copy()
            origin[:3, 3] -= moved
            origin[:3, :3] = turned.T @ pose[:3, :3]
            self.anchor = key, start, initial, origin
        return (tool if np.allclose(pose, tool, atol=1e-10, rtol=0) else pose), grip


class Teleop:
    def __init__(self, controller: Controller, interlocks: Callable[[], Interlocks], stop: Callable[[], None]):
        if set(controller.robots) != set(SIDES) or controller.robots["left"] is controller.robots["right"]:
            raise ValueError("teleoperation requires separate left and right arms")
        if any(e.workspace is None or len(e.speed_limit) != 6 for e in controller.envelopes.values()):
            raise ValueError("Quest needs a workspace and six joint limits per arm")
        if not callable(interlocks) or not callable(stop):
            raise TypeError("the station must supply physical interlocks and a local stop")
        self.controller = controller
        self.interlocks = interlocks
        self.stop = stop
        self.thread = get_ident()
        self.writer = controller.writer()
        self.boot = None
        self.captured = self.changed = self.deadline = self.feedback = 0.0
        self.phase = "closed"
        self.generation = secrets.randbits(63) + 1
        self.hands = None
        self.row: dict[str, Command] = {}
        self.clutches: dict[str, Clutch] = {}

    def __enter__(self):
        if self.thread != get_ident() or self.boot is not None or self.phase != "closed":
            raise RuntimeError("operator unavailable")
        self.writer.__enter__()
        self.phase = "preview"
        try:
            self.observe()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.thread != get_ident():
            raise RuntimeError("wrong operator thread")
        if self.phase != "closed":
            try:
                self.release()
                while self.phase == "stopping":
                    time.sleep(DT)
                    self.observe()
            finally:
                if self.phase == "stopping":
                    self.controller.recovery_required = True
                self.phase = "closed"
                self.writer.__exit__(None, None, None)

    def _change(self, phase):
        self.phase = phase
        self.changed = time.monotonic()
        self.generation += 1
        self.hands = None
        self.clutches.clear()
        self.row.clear()

    def release(self):
        if self.thread != get_ident():
            raise RuntimeError("wrong operator thread")
        if self.phase in ("armed", "active"):
            self._change("stopping")
            try:
                self.stop()
            except BaseException:
                self.controller.recovery_required = True
                self._change("fault")
                raise
            self.changed = time.monotonic()

    def _check(self):
        if self.thread != get_ident() or self.phase in ("closed", "fault"):
            raise RuntimeError("invalid operator session")
        feedback = time.monotonic()
        for robot in self.controller.robots.values():
            check = getattr(robot, "check_teleop", None)
            if not callable(check):
                raise TypeError("the arm cannot verify motor feedback")
            stamp = check(MAX_INPUT_GAP)
            if not 0 < stamp <= time.monotonic():
                raise RuntimeError("invalid motor receive time")
            feedback = min(feedback, stamp)
        state = self.interlocks()
        if (
            not isinstance(state.boot, str)
            or not state.boot
            or (self.boot is not None and state.boot != self.boot)
            or time.monotonic() - feedback >= MAX_INPUT_GAP
            or not self.captured <= state.captured <= time.monotonic() < state.captured + MAX_INPUT_GAP
            or type(state.stopped) is not bool
            or not all(
                v is True for v in (state.exclusive, state.powered, state.ready, state.watchdog, state.estop_clear)
            )
        ):
            raise RuntimeError("missing, stale or unsafe station feedback")
        self.boot, self.captured = state.boot, state.captured
        self.feedback = min(feedback, state.captured)
        return state

    def observe(self):
        try:
            if self.phase in ("armed", "active") and time.monotonic() >= self.deadline:
                self.release()
            state = self._check()
            if self.phase == "stopping":
                if time.monotonic() - self.changed >= 2:
                    raise RuntimeError("unconfirmed stop requires local recovery")
                if state.stopped and self.feedback > self.changed:
                    self.controller.sent = self.read()
                    self.controller.trailing.clear()
                    self._change("preview")
            waiting = self.phase in ("preview", "armed") or (self.phase == "active" and not self.row)
            if waiting and not state.stopped:
                raise RuntimeError("arm motion without control")
            return state
        except BaseException:
            self._trip()
            raise

    def _trip(self):
        if self.phase not in ("closed", "fault"):
            held = self.phase in ("armed", "active")
            if held or self.phase == "stopping":
                self.controller.recovery_required = True
            self._change("fault")
            if held:
                self.stop()

    def take(self):
        if self.phase == "preview" and self.observe().stopped:
            self._change("armed")
            self.deadline = self.changed + 15
            return True
        return False

    def activate(self):
        state = self.observe()
        if (
            self.phase != "armed"
            or not state.stopped
            or self.feedback <= self.changed
            or time.monotonic() >= self.deadline
        ):
            return False
        self._change("active")
        self.deadline = self.changed + MAX_INPUT_GAP
        return True

    def input(self, hands: tuple[Hand, Hand], generation: int, expires: float):
        now = time.monotonic()
        if self.thread != get_ident() or self.phase != "active" or self.generation != generation:
            return False
        if (
            not now < min(self.deadline, expires)
            or not math.isfinite(expires)
            or len(hands) != 2
            or any(not isinstance(h, Hand) for h in hands)
            or (self.hands is None and not all(h.neutral() for h in hands))
        ):
            self.release()
            return False
        self.hands = hands
        self.deadline = min(now + MAX_INPUT_GAP, expires)
        return True

    def read(self):
        measured = self.controller.read()
        for side, at in measured.items():
            if not 0 <= time.monotonic() - at.t < MAX_INPUT_GAP:
                raise RuntimeError("stale arm measurement")
            pose = self.controller.kinematics[side].fk(at.q)
            self.controller.envelopes[side].require_inside(rigid(pose, side), side)
        return measured

    def step(self, authorized: Callable[[], bool]):
        try:
            self.observe()
            if self.phase in ("active", "armed") and authorized() is not True:
                self.release()
                return
            if self.phase != "active" or self.hands is None:
                return
            start = time.monotonic()
            measured = self.read()
            if not self.row:
                self.tick = 0
                self.clutches = {side: Clutch() for side in SIDES}
                for side, at in measured.items():
                    pose = self.controller.kinematics[side].fk(at.q)
                    self.row[side] = Command(at.q, at.grip, pose, at.q, at.q)
            target = {}
            for side, hand in zip(SIDES, self.hands, strict=True):
                old = self.row[side]
                arm = self.controller.kinematics[side]
                pose, grip = self.clutches[side].target(hand, old.pose, old.grip, arm.fk(measured[side].q))
                envelope = self.controller.envelopes[side]
                cmd = follow_pose(side, old, rigid(pose, side), grip, arm, envelope)
                envelope.require_inside(rigid(cmd.pose, side), side)
                target[side] = cmd

            def before_write(side: str) -> bool:
                state = self._check()
                if not self.tick and not state.stopped:
                    raise RuntimeError("arm moved before the neutral hold")
                current = self.read()
                if any(np.max(np.abs(target[s].q - at.q)) > MAX_LEAD_RAD for s, at in current.items()):
                    raise RuntimeError("arm too far behind the operator")
                return (
                    authorized() is True
                    and self.phase == "active"
                    and time.monotonic()
                    < min(self.deadline, self.feedback + MAX_INPUT_GAP, current[side].t + MAX_INPUT_GAP)
                )

            count = substeps(self.tick + 1)
            for i in range(1, count + 1):
                if not self.controller._send(
                    self.row, target, i / count, start + DT * i / count, before_write=before_write
                ):
                    self.release()
                    return
            self.row = target
            self.tick += 1
        except BaseException:
            self._trip()
            raise
