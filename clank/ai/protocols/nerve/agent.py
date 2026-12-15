import dataclasses
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation, Slerp

from clank.ai.protocols.nerve.llm import LLM, Call, Turn
from clank.ai.protocols.nerve.primitives import (
    PRIMITIVES,
    ArmTarget,
    Move,
    Primitive,
    Refused,
    Scene,
)
from clank.types import HORIZON, HZ, RTC, Hold, JointState, PoseChunk

SYSTEM = (
    "You control robot arms by calling the primitives you are given. Each turn you are shown the cameras and where "
    "each arm's tool is. Call primitives to act; you see what they did on the next turn. Positions are metres in "
    "each arm's own base frame, and gripper apertures run from 0 (closed) to 1 (open). Arms named in the same turn "
    "move together, and each arm takes one move a turn. Call done when the task is complete or cannot be done."
)
IMAGE_WIDTH = 640
JPEG_QUALITY = 80
SETTLE_S = 0.25


def _segment(first_tick: int, start: ArmTarget, end: ArmTarget, remaining: float) -> PoseChunk:
    u = np.minimum(1.0, np.arange(1, HORIZON + 1) / max(remaining, 1.0))
    poses = np.tile(start.T_base_tcp, (HORIZON, 1, 1))
    poses[:, :3, 3] += u[:, None] * (end.T_base_tcp[:3, 3] - start.T_base_tcp[:3, 3])
    if start is not end:
        rotations = Rotation.from_matrix(np.stack([start.T_base_tcp[:3, :3], end.T_base_tcp[:3, :3]]))
        poses[:, :3, :3] = Slerp([0, 1], rotations)(u).as_matrix()
    return PoseChunk(first_tick, poses, (1 - u) * start.grip + u * end.grip)


class NervePolicy:
    def __init__(self, config: Mapping[str, Any], llm: LLM, primitives: Sequence[Primitive] = PRIMITIVES) -> None:
        self._think_s = float(config["think_s"])
        if not np.isfinite(self._think_s) or self._think_s <= 0:
            raise ValueError(f"think_s must be finite and positive, got {self._think_s}")
        self._llm = llm
        self._primitives = {primitive.tool.name: primitive for primitive in primitives}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nerve")
        self._pending: Future[Turn] | None = None
        self._closed = False
        self.reset_episode()

    def _ask(self, rtc: RTC) -> Future[Turn]:
        latest = rtc.observations[-1]
        self._turns.append(_observation(latest.frames, latest.states, latest.poses, rtc.prompt))
        return self._pool.submit(
            self._llm.reply, _latest_images_only(self._turns), [p.tool for p in self._primitives.values()]
        )

    def prepare(self, rtc: RTC) -> None:
        self._refuse_closed()
        try:
            self._ask(rtc).result()
        finally:
            self.reset_episode()

    def infer(self, rtc: RTC) -> dict[str, PoseChunk] | Hold:
        self._refuse_closed()
        origin = {side: ArmTarget(chunk.T_base_tcp[-1], float(chunk.grip[-1])) for side, chunk in rtc.committed.items()}
        if not self._home:
            self._home = origin
        if not self._done and rtc.capture_tick >= self._busy_until and self._pending is None:
            self._targets = origin
            self._moves = {}
            self._pending = self._ask(rtc)
            self._asked = rtc.capture_tick
        if self._pending is not None:
            if self._pending.done():
                answer = self._pending.result()
                self._pending = None
                self._turns.append(answer)
                moves: dict[str, Move] = {}
                for call in answer.calls:
                    self._turns.append(Turn("tool", self._run(call, moves), call_id=call.id))
                self._moves = moves
                self._start = rtc.first_tick - 1
                duration = max((move.seconds for move in moves.values()), default=0.0)
                self._busy_until = self._start + math.ceil(HZ * (duration + SETTLE_S))
            elif rtc.capture_tick - self._asked > self._think_s * HZ:
                raise TimeoutError(f"no answer from the language model in {self._think_s:g} s")
            else:
                return Hold(rtc.first_tick)
        chunks = {}
        for side, start in origin.items():
            move = self._moves.get(side)
            target = move.target if move else start
            remaining = self._start + move.seconds * HZ - (rtc.first_tick - 1) if move else 0.0
            chunks[side] = _segment(rtc.first_tick, start, target, remaining)
        return chunks

    def _run(self, call: Call, moves: dict[str, Move]) -> str:
        primitive = self._primitives.get(call.name)
        if primitive is None:
            return f"Refused: there is no primitive {call.name!r}; the primitives are {sorted(self._primitives)}."
        try:
            outcome = primitive.run(Scene(self._targets, self._home), call.arguments)
        except Refused as refusal:
            return f"Refused: {refusal}."
        twice = sorted(set(outcome.moves) & set(moves))
        if twice:
            return f"Refused: the {twice} arms already have a move this turn; call again next turn."
        moves.update(outcome.moves)
        self._done = self._done or outcome.done
        return outcome.text

    def reset_episode(self) -> None:
        self._refuse_closed()
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None
        self._targets: dict[str, ArmTarget] = {}
        self._home: dict[str, ArmTarget] = {}
        self._moves: dict[str, Move] = {}
        self._turns = [Turn("system", SYSTEM)]
        self._done = False
        self._start = self._busy_until = 0

    def _refuse_closed(self) -> None:
        if self._closed:
            raise RuntimeError("the Nerve policy is closed")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._llm.close()


def _observation(
    frames: Mapping[str, npt.NDArray[np.uint8]],
    states: Mapping[str, JointState],
    poses: Mapping[str, npt.NDArray[np.float64]],
    prompt: str,
) -> Turn:
    """What the model is shown: the task, each arm's measured tool position and gripper, and every camera."""
    lines = [f"Task: {prompt}"]
    for side in sorted(poses):
        x, y, z = poses[side][:3, 3]
        lines.append(f"{side} arm: tool at x={x:.3f} y={y:.3f} z={z:.3f} m, gripper {states[side].grip:.2f}")
    roles = sorted(frames)
    lines.append(f"The images are, in order: {', '.join(roles)}.")
    return Turn("user", "\n".join(lines), images=tuple(_jpeg(frames[role]) for role in roles))


def _jpeg(image: npt.NDArray[np.uint8]) -> bytes:
    """One (H, W, 3) BGR frame as a JPEG no wider than `IMAGE_WIDTH`."""
    height, width = image.shape[:2]
    if width > IMAGE_WIDTH:
        resized = cv2.resize(image, (IMAGE_WIDTH, round(height * IMAGE_WIDTH / width)), interpolation=cv2.INTER_AREA)
        image = np.asarray(resized, dtype=np.uint8)
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("OpenCV could not encode the frame as JPEG")
    return jpeg.tobytes()


def _latest_images_only(turns: Sequence[Turn]) -> list[Turn]:
    """The conversation with images kept on the newest observation only: older ones keep their words."""
    newest = max(i for i, turn in enumerate(turns) if turn.role == "user")
    return [
        dataclasses.replace(turn, images=()) if turn.images and i != newest else turn for i, turn in enumerate(turns)
    ]
