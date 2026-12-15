from clank.ai.model import Model, Provider
from clank.ai.protocols.abstract import AbstractPolicy

provider = Provider(
    id="abstract",
    name="Abstract",
    protocol=AbstractPolicy,
    models=(
        Model(
            id="verne/v0.5",
            config={"checkpoint": "verne/v0.5", "embodiment": "yam"},
        ),
    ),
)
