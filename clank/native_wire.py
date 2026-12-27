import json
import math
from dataclasses import dataclass

COMMAND_BYTES = 1536
INPUT_BYTES = 1024
POSITION_LIMIT = 20.0
ROTATION_TOLERANCE = 0.001
NEUTRAL = 0.1


def require(valid: bool) -> None:
    if not valid:
        raise ValueError("Invalid native message")


def uint(value, bits=64, minimum=1):
    require(type(value) is int and minimum <= value < 1 << bits)
    return value


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs))
    return result


def fields(row, names):
    require(type(row) is dict and row.keys() == set(names.split()))
    return row


def decode(payload, limit):
    require(type(payload) is bytes and 0 < len(payload) <= limit)
    return json.loads(payload.decode("utf-8"), object_pairs_hook=unique)


def array(row, size):
    require(type(row) is list and len(row) == size)
    return row


def scalar(value, low, high):
    require(type(value) in (float, int) and low <= value <= high)
    return float(value)


@dataclass(frozen=True)
class Hand:
    position: tuple[float, ...]
    orientation: tuple[float, ...]
    grip: float
    trigger: float

    @classmethod
    def read(cls, row):
        fields(row, "position orientation grip trigger tracked")
        require(row["tracked"] is True)
        position = tuple(
            scalar(x, -POSITION_LIMIT, POSITION_LIMIT) for x in array(row["position"], 3)
        )
        rotation = tuple(scalar(x, -2, 2) for x in array(row["orientation"], 4))
        require(abs(math.fsum(x * x for x in rotation) - 1) <= ROTATION_TOLERANCE)
        return cls(position, rotation, scalar(row["grip"], 0, 1), scalar(row["trigger"], 0, 1))

    def neutral(self):
        return max(self.trigger, self.grip) < NEUTRAL


@dataclass(frozen=True)
class Sample:
    hands: tuple[Hand, Hand]
    references: tuple[int, ...]

    @classmethod
    def read(cls, row):
        fields(row, "hands state_sequence camera_sequences")
        left, right = array(row["hands"], 2)
        cameras = array(row["camera_sequences"], 3)
        refs = (uint(row["state_sequence"]), *(uint(x) for x in cameras))
        return cls((Hand.read(left), Hand.read(right)), refs)

    def neutral(self):
        return all(hand.neutral() for hand in self.hands)


@dataclass(frozen=True)
class Command:
    leader: int
    sequence: int
    generation: int
    previous: int
    observed: int
    action: str
    sample: Sample | None

    @classmethod
    def read(cls, payload):
        row = fields(decode(payload, COMMAND_BYTES), "request generation")
        request = fields(row["request"], "id action observed_status generation sample")
        identity = fields(request["id"], "leader sequence")
        revision = uint(row["generation"])
        previous = uint(request["generation"], minimum=0)
        action = request["action"]
        require(action in ("takeover", "activate", "resume", "handback"))
        require((previous == 0) == (action == "takeover"))
        if action == "handback":
            require(request["sample"] is None and revision == previous)
            sample = None
        else:
            sample = Sample.read(request["sample"])
            require(sample.neutral() and revision > previous)
        return cls(
            uint(identity["leader"], 128),
            uint(identity["sequence"]),
            revision,
            previous,
            uint(request["observed_status"]),
            action,
            sample,
        )

    def outcome(self, observed, stage, reason=None):
        identity = {"leader": self.leader, "sequence": self.sequence}
        receipt = {"id": identity, "generation": self.generation, "stage": stage}
        return {"receipt": receipt, "observed_status": uint(observed), "blocked": reason}


@dataclass(frozen=True)
class Input:
    leader: int
    sequence: int
    generation: int
    observed: int
    sample: Sample

    @classmethod
    def read(cls, payload):
        row = fields(
            decode(payload, INPUT_BYTES), "leader sequence generation observed_status sample"
        )
        return cls(
            uint(row["leader"], 128),
            uint(row["sequence"]),
            uint(row["generation"]),
            uint(row["observed_status"]),
            Sample.read(row["sample"]),
        )
