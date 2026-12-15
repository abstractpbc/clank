from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

HZ = 30
HORIZON = 18
MAX_LEAD = 12
FRAME_OFFSETS = (4, 9, 13, HORIZON)


@dataclass(frozen=True)
class PoseChunk:
    first_tick: int
    T_base_tcp: npt.NDArray[np.float64]
    grip: npt.NDArray[np.float64]


@dataclass(frozen=True)
class Hold:
    first_tick: int


@dataclass(frozen=True)
class JointChunk:
    first_tick: int
    q: npt.NDArray[np.float64]
    grip: npt.NDArray[np.float64]


@dataclass(frozen=True)
class JointState:
    t: float
    q: npt.NDArray[np.float64]
    grip: float


@dataclass(frozen=True)
class Observation:
    tick: int
    t: float
    frames: Mapping[str, npt.NDArray[np.uint8]]
    states: Mapping[str, JointState]
    poses: Mapping[str, npt.NDArray[np.float64]]


@dataclass(frozen=True)
class RTC:
    prompt: str
    observations: tuple[Observation, ...]
    committed: Mapping[str, PoseChunk]

    @property
    def capture_tick(self) -> int:
        return self.observations[-1].tick

    @property
    def frame_ticks(self) -> tuple[int, ...]:
        return tuple(o.tick for o in self.observations)

    @property
    def prefix_rows(self) -> int:
        return len(next(iter(self.committed.values())).grip)

    @property
    def first_tick(self) -> int:
        return self.capture_tick + self.prefix_rows + 1
