from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from clank.ai.policy import Policy


@dataclass(frozen=True)
class Model:
    id: str
    config: Mapping[str, Any]


@dataclass(frozen=True)
class Provider:
    id: str
    name: str
    protocol: Callable[[Mapping[str, Any]], Policy]
    models: tuple[Model, ...]
