import json
import math
import time
from collections.abc import Callable, Mapping
from fractions import Fraction
from threading import Event, Thread
from typing import Protocol

import av

from clank.control import Controller, sleep_until
from clank.teleop import MAX_INPUT_GAP, SIDES, Hand, Interlocks, Teleop
from clank.trajectory import DT

CAMERAS = ("overhead", "wrist_l", "wrist_r")
MAX_VIEW_MS = 240
MAX_PACKET = 1024


class Connection(Protocol):
    def receive(self) -> tuple[int, bytes | None, bytes | None]: ...
    def available(self) -> bool: ...
    def state(self, payload: bytes, confirm: bool) -> None: ...
    def frame(self, index: int, sequence: int, probe: int, age_ms: int, jpeg: bytes) -> None: ...


def _require(condition):
    if not condition:
        raise ValueError("invalid Quest input")


def _unique(pairs):
    fields = dict(pairs)
    _require(len(fields) == len(pairs))
    return fields


def _number(value):
    _require(type(value) in (int, float))
    return float(value)


def _sequence(value):
    _require(type(value) is int and 0 < value < 1 << 64)
    return value


def _hand(raw):
    _require(raw.keys() == {"position", "orientation", "grip", "trigger", "clutch"})
    _require(type(raw["position"]) is list and type(raw["orientation"]) is list)
    return Hand(
        tuple(map(_number, raw["position"])),
        tuple(map(_number, raw["orientation"])),
        _number(raw["grip"]),
        _number(raw["trigger"]),
        raw["clutch"],
    )


def _encode(image):
    height, width, channels = image.shape
    _require(channels == 3 and 0 < height <= 1920 and 0 < width <= 1920 and height * width <= 1920 * 1080)
    codec = av.CodecContext.create("mjpeg", "w")
    codec.width, codec.height = width, height
    codec.pix_fmt = "yuvj420p"
    codec.time_base = Fraction(1, 30)
    codec.thread_count = 1
    codec.qmin = codec.qmax = 6
    return codec


class Quest:
    def __init__(self, operator: Teleop, link: Connection):
        self.operator = operator
        self.link = link
        self.done = Event()
        self.probe = self.received = self.published = self.confirmed = 0
        self.pending: tuple[int, str] | None = None
        self.failure: Exception | None = None
        self.states: dict[int, tuple[int, float]] = {}
        self.frames: list[dict[int, float]] = [{}, {}, {}]

    def stream(self, index, camera):
        history = {}
        previous = 0
        last_capture = 0.0
        codec = None
        try:
            while not self.done.is_set():
                sequence, captured, pixels = camera.read_timed()
                if self.done.is_set():
                    return
                if (
                    _sequence(sequence) <= previous
                    or not last_capture < captured <= time.monotonic() < captured + MAX_INPUT_GAP
                ):
                    raise RuntimeError("stalled camera")
                previous, last_capture = sequence, captured
                probe = self.probe
                if not probe:
                    continue
                if codec is None:
                    codec = _encode(pixels)
                _require(pixels.shape == (codec.height, codec.width, 3))
                frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
                (packet,) = codec.encode(frame)
                age = math.ceil((time.monotonic() - captured) * 1000)
                if age >= MAX_VIEW_MS or self.done.is_set():
                    continue
                self.link.frame(index, sequence, probe, age, bytes(packet))
                history[sequence] = captured
                if len(history) > 32:
                    del history[next(iter(history))]
                self.frames[index] = history.copy()
        except (RuntimeError, ValueError, OSError, TypeError, av.error.FFmpegError) as error:
            self.failure = error
        finally:
            self.done.set()

    def available(self):
        return (
            self.link.available()
            and not self.done.is_set()
            and all(h and 0 <= time.monotonic() - h[next(reversed(h))] < MAX_INPUT_GAP for h in self.frames)
        )

    def accept(self, data: bytes, *, command: bool):
        _require(0 < len(data) <= MAX_PACKET)
        row = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
        op = self.operator
        sequence = _sequence(row["sequence"])
        action = row["action"]
        if sequence <= self.received:
            return
        self.received = sequence
        if command and action == "release":
            op.release()
            self.pending = sequence, "preview"
            return
        _require(row.keys() == {"sequence", "action", "generation", "state", "cameras", "hands"})
        _require(action in (("take", "activate") if command else ("move",)))
        _require(type(row["generation"]) is int)
        if row["generation"] != op.generation:
            return
        _require(type(row["cameras"]) is list and type(row["hands"]) is list)
        left, right = row["hands"]
        hands = _hand(left), _hand(right)
        generation, measured = self.states.get(_sequence(row["state"]), (None, 0.0))
        views = [h.get(_sequence(n), 0.0) for h, n in zip(self.frames, row["cameras"], strict=True)]
        expires = min(measured, *views) + MAX_VIEW_MS / 1000
        if generation != op.generation or time.monotonic() >= expires or not self.available():
            op.release()
            return
        if not command:
            op.input(hands, generation, expires)
            return
        _require(all(hand.neutral() for hand in hands))
        accepted = op.take() if action == "take" else op.activate()
        if accepted:
            self.pending = sequence, op.phase

    def publish(self):
        op = self.operator
        state = op.observe()
        readings = op.read()
        if not self.probe or op.feedback <= op.changed:
            return
        confirm = self.pending is not None and self.pending[1] == op.phase
        if self.pending is not None and confirm:
            self.confirmed, _ = self.pending
            self.pending = None
        elif self.pending is not None and op.phase == "preview":
            self.pending = None
            self.confirmed = 0
        self.published += 1
        self.states[self.published] = op.generation, op.feedback
        if len(self.states) > 32:
            del self.states[next(iter(self.states))]
        self.link.state(
            json.dumps(
                {
                    "sequence": self.published,
                    "probe": self.probe,
                    "age_ms": math.ceil((time.monotonic() - op.feedback) * 1000),
                    "phase": op.phase,
                    "generation": op.generation,
                    "confirmed": self.confirmed,
                    "stopped": state.stopped,
                    "powered": state.powered,
                    "ready": state.ready,
                    "watchdog": state.watchdog,
                    "estop_clear": state.estop_clear,
                    "grips": [readings[s].grip for s in SIDES],
                    "joints": [readings[s].q.tolist() for s in SIDES],
                    "slipping": [s in op.clutches and op.clutches[s].slipping for s in SIDES],
                },
                allow_nan=False,
                separators=(",", ":"),
            ).encode(),
            confirm,
        )

    def run(self, cameras):
        streams = []
        try:
            for i, name in enumerate(CAMERAS):
                thread = Thread(target=self.stream, args=(i, cameras[name]), name=name)
                thread.start()
                streams.append(thread)
            while not self.done.is_set():
                started = time.monotonic()
                self.probe, command, sample = self.link.receive()
                if command is not None:
                    self.accept(command, command=True)
                elif sample is not None:
                    self.accept(sample, command=False)
                self.operator.step(self.available)
                self.publish()
                sleep_until(started + DT)
            raise RuntimeError("camera stream interrupted") from self.failure
        finally:
            self.done.set()
            try:
                self.operator.release()
            finally:
                for thread in streams:
                    thread.join(timeout=0.5)
                if any(t.is_alive() for t in streams):
                    self.operator.controller.recovery_required = True
                    raise RuntimeError("camera capture did not stop")


def serve(
    controller: Controller,
    cameras: Mapping,
    interlocks: Callable[[], Interlocks],
    stop: Callable[[], None],
    link: Connection,
):
    if len({id(cameras[name]) for name in CAMERAS}) != 3:
        raise ValueError("Quest needs three distinct cameras")
    with Teleop(controller, interlocks, stop) as operator:
        Quest(operator, link).run(cameras)
