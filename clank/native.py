from dataclasses import dataclass
from threading import Lock
from time import monotonic

from .native_wire import Command, Input, uint

MAX_COMMAND_AGE = 500
MAX_INPUT_AGE = 250
MAX_INPUT_GAP = 180
MAX_OBSERVATION_AGE = 500
CONFIRMATION = 2
LEASE = 15


@dataclass(frozen=True)
class Admission:
    session: object
    payload: bytes
    status: int
    observed_at: float
    oldest_capture: float
    reconciled: bool = False


@dataclass(frozen=True)
class Feedback:
    captured: float
    powered: bool
    driving: bool
    ready: bool | None = None
    watchdog: bool | None = None
    estop_clear: bool | None = None
    faults_clear: bool | None = None

    def clear(self):
        return all(
            x is True for x in (self.ready, self.watchdog, self.estop_clear, self.faults_clear)
        )


@dataclass(frozen=True, eq=False)
class Intent:
    action: str
    leader: int
    sequence: int
    generation: int


def fresh(now, stamp, limit):
    return type(stamp) in (int, float) and 0 <= now - stamp < limit / 1000


class NativeStation:
    def __init__(self, leader: int, *, clock=monotonic):
        self.leader = uint(leader, 128)
        self.session = object()
        self.clock = clock
        self.lock = Lock()
        self.phase = "idle"
        self.reading: Feedback | None = None
        self.pending: Command | None = None
        self.intent: Intent | None = None
        self.dispatched: float | None = None
        self.generation = self.highest = self.last_command = self.last_input = 0
        self.dispatch_before = self.deadline = 0.0
        self.status_sequence = 0
        self.lease_until = 0.0
        self.active_status = 0
        self.epoch = 0
        self.sample: Input | None = None

    def _stop(self, phase):
        self.epoch += 1
        self.sample = self.pending = self.intent = self.dispatched = None
        self.deadline = 0.0
        self.phase = phase

    def _poll(self):
        now = self.clock()
        f = self.reading
        if self.phase in ("idle", "recovery"):
            return now
        if (
            now >= self.lease_until
            or f is None
            or not f.clear()
            or not fresh(now, f.captured, MAX_INPUT_GAP)
        ):
            self._stop("recovery")
        elif self.pending is not None:
            if now >= self.deadline:
                self._stop("recovery")
        elif not f.powered:
            self._stop("recovery")
        elif self.phase == "active" and (now >= self.deadline or not f.driving):
            self._stop("suspended")
        elif self.phase == "armed" and f.driving:
            self._stop("recovery")
        return now

    def disconnect(self):
        with self.lock:
            self._stop("recovery")

    def suspend(self):
        with self.lock:
            if self.pending:
                self._stop("recovery")
            elif self.phase in ("active", "armed"):
                self._stop("suspended")

    def power_lost(self):
        with self.lock:
            if self.phase != "idle" and not (self.pending and self.pending.action == "handback"):
                self._stop("recovery")

    def _valid(self, grant, packet, now, limit):
        return (
            grant.session is self.session
            and packet.leader == self.leader
            and type(grant.status) is int
            and max(self.status_sequence, packet.observed) <= grant.status < 1 << 64
            and fresh(now, grant.observed_at, limit)
            and fresh(now, grant.oldest_capture, MAX_OBSERVATION_AGE)
        )

    def _block(self, cmd, grant, now):
        self.last_command = cmd.sequence
        if not self._valid(grant, cmd, now, MAX_COMMAND_AGE):
            return "stale"
        if self.phase == "recovery":
            return "local_recovery"
        if self.pending:
            return "busy"
        f = self.reading
        if f is None or not f.clear() or not fresh(now, f.captured, MAX_INPUT_GAP):
            return "interlock"
        if (
            cmd.previous != self.generation
            or cmd.action != "handback"
            and cmd.generation <= self.highest
        ):
            return "invalid"
        if cmd.action == "takeover":
            if self.phase != "idle" or f.powered or f.driving:
                return "busy"
        elif not f.powered or self.phase == "idle":
            return "local_recovery"
        elif cmd.action == "activate" and (self.phase != "armed" or f.driving):
            return "interlock"
        elif cmd.action == "resume" and (
            self.phase != "suspended" or f.driving or grant.reconciled is not True
        ):
            return "unconfirmed"
        return None

    def command(self, grant: Admission):
        try:
            cmd = Command.read(grant.payload)
        except (ValueError, OverflowError, RecursionError):
            self.suspend()
            return None
        with self.lock:
            now = self._poll()
            if grant.session is not self.session or cmd.leader != self.leader:
                return None
            if (
                cmd.sequence <= self.last_command
                or type(grant.status) is not int
                or not 0 < grant.status < 1 << 64
            ):
                return None
            reason = self._block(cmd, grant, now)
            if reason:
                if self.phase == "active":
                    self._stop("suspended")
                return cmd.outcome(grant.status, "rejected", reason)
            self._stop("pending")
            self.highest = cmd.generation
            self.pending = cmd
            self.status_sequence = grant.status
            self.dispatch_before = min(
                grant.observed_at + MAX_COMMAND_AGE / 1000,
                grant.oldest_capture + MAX_OBSERVATION_AGE / 1000,
            )
            self.deadline = grant.observed_at + CONFIRMATION
            self.lease_until = grant.observed_at + LEASE
            return cmd.outcome(grant.status, "accepted")

    def take_intent(self):
        with self.lock:
            now = self._poll()
            cmd = self.pending
            if cmd is None or self.intent is not None:
                return None
            f = self.reading
            if (
                now >= self.dispatch_before
                or f is None
                or f.powered != (cmd.action != "takeover")
                or cmd.action != "handback"
                and f.driving
            ):
                self._stop("recovery")
                return None
            self.intent = Intent(cmd.action, cmd.leader, cmd.sequence, cmd.generation)
            self.dispatched = now
            return self.intent

    def measure(self, f: Feedback, status: int, applied: Intent | None = None):
        with self.lock:
            now = self._poll()
            if (
                type(status) is not int
                or not max(1, self.status_sequence) <= status < 1 << 64
                or type(f.powered) is not bool
                or type(f.driving) is not bool
                or not fresh(now, f.captured, MAX_INPUT_GAP)
                or self.reading is not None
                and f.captured <= self.reading.captured
                or f.driving
                and not f.powered
            ):
                self._stop("recovery")
                return None
            self.status_sequence = status
            self.reading = f
            cmd = self.pending
            if cmd is None:
                self._poll()
                return None
            if (
                not f.clear()
                or (f.driving and cmd.action == "takeover")
                or (not f.powered and cmd.action in ("activate", "resume"))
            ):
                self._stop("recovery")
                return cmd.outcome(status, "rejected", "local_recovery")
            if applied is None:
                return None
            if (
                applied is not self.intent
                or self.dispatched is None
                or f.captured <= self.dispatched
                or status <= cmd.observed
            ):
                self._stop("recovery")
                return cmd.outcome(status, "rejected", "local_recovery")
            active = cmd.action in ("activate", "resume")
            release = cmd.action == "handback"
            if f.powered == release or f.driving != active:
                self._stop("recovery")
                return cmd.outcome(status, "rejected", "local_recovery")
            self._stop("idle" if release else "active" if active else "armed")
            self.generation = 0 if release else cmd.generation
            self.last_input = 0
            if active:
                self.active_status = status
                self.deadline = now + MAX_INPUT_AGE / 1000
            return cmd.outcome(status, "confirmed")

    def input(self, grant: Admission):
        try:
            packet = Input.read(grant.payload)
        except (ValueError, OverflowError, RecursionError):
            self.suspend()
            return False
        with self.lock:
            now = self._poll()
            if self.phase != "active":
                return False
            old = self.sample
            if (
                not self._valid(grant, packet, now, MAX_INPUT_AGE)
                or packet.observed < self.active_status
                or packet.generation != self.generation
                or packet.sequence <= self.last_input
                or old is None
                and not packet.sample.neutral()
                or old is not None
                and (
                    packet.observed < old.observed
                    or any(
                        x < y
                        for x, y in zip(
                            packet.sample.references, old.sample.references, strict=True
                        )
                    )
                )
            ):
                self._stop("suspended")
                return False
            self.last_input = packet.sequence
            self.status_sequence = grant.status
            self.sample = packet
            self.lease_until = grant.observed_at + LEASE
            self.deadline = min(
                now + MAX_INPUT_GAP / 1000,
                grant.observed_at + MAX_INPUT_AGE / 1000,
                grant.oldest_capture + MAX_OBSERVATION_AGE / 1000,
            )
            return True

    def targets(self):
        with self.lock:
            self._poll()
            if not self.sample:
                return self.epoch, {}
            return self.epoch, dict(zip(("left", "right"), self.sample.sample.hands, strict=True))

    def status(self):
        with self.lock:
            now = self._poll()
            f = self.reading
            if f and not fresh(now, f.captured, MAX_INPUT_GAP):
                f = None
            if self.phase == "recovery":
                owner = "ambiguous"
            elif self.phase == "idle":
                owner = "idle"
            else:
                owner = {"held": {"leader": self.leader}}
            return {
                "owner": owner,
                "generation": self.generation,
                "phase": self.phase,
                "powered": f.powered if f else None,
                "driving": f.driving if f else None,
                "watchdog": f.watchdog if f else None,
                "estop_clear": f.estop_clear if f else None,
                "faults_clear": f.faults_clear if f else None,
                "ready": f.ready if f and f.faults_clear is True else None,
            }
