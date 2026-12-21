from collections.abc import Mapping
from typing import Protocol

import numpy as np
import numpy.typing as npt

type Target = tuple[npt.NDArray[np.float64], float]


class Operator(Protocol):
    driving: bool

    def observe(self, frames: Mapping[str, npt.NDArray[np.uint8]]) -> None: ...

    def target(self, tools: Mapping[str, Target]) -> Mapping[str, Target]: ...

    def close(self) -> None: ...
