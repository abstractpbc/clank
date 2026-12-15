from collections.abc import Mapping
from typing import Any

import numpy as np

from clank.ai.policy import EpisodeReset
from clank.poses import from_rot6d, rot6d
from clank.types import HORIZON, HZ, RTC, Observation, PoseChunk

SIDES = ("left", "right")


def _state(obs: Observation) -> dict[str, list[float]]:
    state = {}
    for side in SIDES:
        pose = obs.poses[side]
        state[f"{side}_eef_xyz"] = pose[:3, 3].tolist()
        state[f"{side}_eef_rot6"] = rot6d(pose)
        state[f"{side}_grip"] = [obs.states[side].grip]
    return state


def _targets(rtc: RTC) -> list[list[float]]:
    rows = []
    for i in range(rtc.prefix_rows):
        row = []
        for side in SIDES:
            arm = rtc.committed[side]
            pose = arm.T_base_tcp[i]
            row.extend([*pose[:3, 3], *rot6d(pose), arm.grip[i]])
        rows.append(row)
    return rows


class AbstractPolicy:
    def __init__(self, config: Mapping[str, Any]) -> None:
        try:
            import abstract
            from abstract import RTC as AbstractRTC
        except ImportError as error:
            raise ImportError("the Abstract provider requires an RTC-capable abstract-client (0.6 or newer)") from error
        self._rtc = AbstractRTC
        self._reset = abstract.EpisodeResetError
        self._checkpoint = config["checkpoint"]
        self._client = abstract.client(checkpoint=self._checkpoint, embodiment=config["embodiment"])
        self._prompt = ""

    def prepare(self, rtc: RTC) -> None:
        if set(rtc.committed) != set(SIDES):
            raise ValueError("Verne needs left and right arms")
        if set(rtc.observations[-1].frames) != {"overhead", "wrist_l", "wrist_r"}:
            raise ValueError("Verne needs overhead, wrist_l and wrist_r cameras")
        self._prompt = rtc.prompt
        self._client[self._checkpoint].prepare(self._prompt)

    def infer(self, rtc: RTC) -> dict[str, PoseChunk]:
        request = self._rtc(rtc.capture_tick, rtc.frame_ticks, _targets(rtc))
        for obs in rtc.observations:
            frames = {role: np.ascontiguousarray(bgr[:, :, ::-1]) for role, bgr in obs.frames.items()}
            self._client.set_observation(frames, {"prompt": rtc.prompt, "state": _state(obs)}, tick=obs.tick)
        try:
            answer = self._client.get_action(rtc=request)
        except self._reset as error:
            raise EpisodeReset(str(error)) from error
        if answer.first_tick != rtc.first_tick or answer.prefix_rows != rtc.prefix_rows or answer.dt != 1 / HZ:
            raise ValueError("Abstract returned a different RTC schedule")
        result = {}
        for side in SIDES:
            rows = np.asarray(getattr(answer, side), dtype=np.float64)
            if rows.shape != (HORIZON, 10) or not np.isfinite(rows).all():
                raise ValueError(f"invalid Abstract {side} targets")
            result[side] = PoseChunk(answer.first_tick, from_rot6d(rows[:, :9], side), rows[:, 9])
        return result

    def reset_episode(self) -> None:
        self._client.reset_episode()
        self._client[self._checkpoint].prepare(self._prompt)

    def close(self) -> None:
        self._client.close()
