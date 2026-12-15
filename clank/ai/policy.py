from collections.abc import Mapping
from typing import Protocol

from clank.types import RTC, Hold, JointChunk, PoseChunk


class PolicyNotReady(Exception):
    def __init__(self, reason: str, retry_after_s: float) -> None:
        super().__init__(f"{reason}; ask again in {retry_after_s:g} s")
        self.reason = reason
        self.retry_after_s = retry_after_s


class EpisodeReset(Exception):
    pass


class Policy(Protocol):
    def prepare(self, rtc: RTC) -> None: ...

    def infer(self, rtc: RTC) -> Mapping[str, PoseChunk | JointChunk] | Hold: ...

    def reset_episode(self) -> None: ...

    def close(self) -> None: ...
