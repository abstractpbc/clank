from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from clank.types import HORIZON, HZ, RTC, JointChunk


def _sample_times(log: Any) -> np.ndarray:
    times = log["t"]
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("recorded command times must increase")
    if "tick" not in log:
        start = times[0]
        if "chunk_arrived" in log and len(log["chunk_arrived"]):
            start = max(start, log["chunk_arrived"][0] - float(log["started"]))
        if start > times[-1]:
            raise ValueError("recording ended before the first command")
        return np.arange(start, times[-1] + 1 / HZ, 1 / HZ)

    ticks, episodes = log["tick"], log["episode"]
    scheduled = np.arange(len(log["chunk_first_tick"]))
    if "chunk_holding" in log:
        scheduled = scheduled[np.logical_not(log["chunk_holding"])]
    if not len(scheduled):
        raise ValueError("the recording holds no scheduled motion")
    first = log["chunk_first_tick"][scheduled[0]]
    episode = log["chunk_episode"][scheduled[0]]
    anchors = np.flatnonzero((ticks >= 0) & ((episodes > episode) | ((episodes == episode) & (ticks >= first))))
    if not len(anchors) or ticks[anchors[0]] != first or episodes[anchors[0]] != episode:
        raise ValueError("missing first scheduled command")
    samples = []
    for indices in np.split(anchors, np.flatnonzero(np.diff(episodes[anchors])) + 1):
        if np.any(np.diff(ticks[indices]) != 1):
            raise ValueError("missing RTC command in recording")
        if samples:
            start, end = samples[-1][-1], times[indices[0]]
            intervals = int(np.ceil((end - start) * HZ))
            samples.append(np.linspace(start, end, intervals + 1)[1:-1])
        samples.append(times[indices])
    return np.concatenate(samples)


class RecordingPolicy:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self._path = Path(config["recording"])
        self._closed = False
        with np.load(self._path) as log:
            sides = sorted(name.removesuffix("_commanded") for name in log.files if name.endswith("_commanded"))
            if not sides or "t" not in log or not len(log["t"]):
                raise ValueError(f"{self._path} holds no recorded commands")
            times = log["t"]
            self._commands = {side: log[f"{side}_commanded"] for side in sides}
            for side, commands in self._commands.items():
                if commands.ndim != 2 or len(commands) != len(times) or commands.shape[1] < 2:
                    raise ValueError(f"invalid {side} command log")
            sample = _sample_times(log)
            self._commands = {
                side: np.stack([np.interp(sample, times, column) for column in rows.T], axis=1)
                for side, rows in self._commands.items()
            }

    def prepare(self, rtc: RTC) -> None:
        if self._closed:
            raise RuntimeError(f"the recording {self._path} is closed")
        if self._commands.keys() != rtc.committed.keys():
            raise ValueError("the recording and workcell have different arms")
        for side, state in rtc.observations[-1].states.items():
            if self._commands[side].shape[1] != len(state.q) + 1:
                raise ValueError(f"the {side} arm has a different number of joints from the recording")

    def infer(self, rtc: RTC) -> dict[str, JointChunk]:
        self.prepare(rtc)
        indices = rtc.capture_tick + np.arange(HORIZON)
        result = {}
        for side, commands in self._commands.items():
            rows = commands[np.minimum(indices, len(commands) - 1)]
            result[side] = JointChunk(rtc.first_tick, rows[:, :-1], rows[:, -1])
        return result

    def reset_episode(self) -> None:
        if self._closed:
            raise RuntimeError(f"the recording {self._path} is closed")

    def close(self) -> None:
        self._closed = True
