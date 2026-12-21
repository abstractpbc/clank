import argparse
import contextlib
import pkgutil
import signal
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from clank.ai import EpisodeReset, Policy, PolicyNotReady, create_policy, find_model
from clank.control import CONTROL_HZ, Answer, Controller, predict, sleep_until, substeps
from clank.kinematics import Kinematics
from clank.metal import Camera, Robot, Workcell, load_workcell
from clank.operator import Operator
from clank.recorder import MotionRecorder, RunLog
from clank.trajectory import DT, CommandQueue, follow
from clank.types import FRAME_OFFSETS, HORIZON, MAX_LEAD, RTC, JointState, Observation

PARK_S = 4.0
PARK_HZ = 50.0
PLAN_GAP_S = 3.0


class SimulatedArm:
    def __init__(self, q: tuple[float, ...], grip: float) -> None:
        self.q = np.asarray(q, dtype=np.float64)
        self.grip = grip

    def read(self) -> JointState:
        return JointState(time.monotonic(), self.q.copy(), self.grip)

    def command(self, q: np.ndarray, grip: float) -> None:
        self.q, self.grip = q.copy(), grip

    def close(self) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Drive a workcell with a real-time chunking policy.")
    parser.add_argument("--policy", required=True, help="the model, as <provider id>/<model id>")
    parser.add_argument("--workcell", required=True, help="the robot station, by its workcell id")
    parser.add_argument("--prompt", required=True, help="the task, in words")
    parser.add_argument("--seconds", required=True, type=float, help="how long the model drives the arms")
    parser.add_argument("--max-wait-s", required=True, type=float, help="how long to wait for the model to start")
    parser.add_argument(
        "--rtc-lead",
        type=int,
        choices=range(1, MAX_LEAD + 1),
        default=MAX_LEAD,
        help="number of future commands to commit at each capture (default 12)",
    )
    parser.add_argument("--dry-run", action="store_true", help="use simulated arms at rest with the workcell cameras")
    parser.add_argument("--operator", type=pkgutil.resolve_name, help="who may take the arms over, as module:Class")
    parser.add_argument("--out", required=True, type=Path, help="a new directory for the run's log")
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in (args.seconds, args.max_wait_s)):
        parser.error("--seconds and --max-wait-s must be finite and positive")
    find_model(args.policy)
    workcell = load_workcell(args.workcell)
    args.out.mkdir(parents=True)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    kinematics = {side: arm.kinematics() for side, arm in workcell.arms.items()}
    for side, arm in workcell.arms.items():
        rest = np.array(arm.rest_q)
        kinematics[side].require_limits(rest)
        arm.safety.require_inside(kinematics[side].fk(rest), f"the {side} arm's tool at rest")
    with contextlib.ExitStack() as stack:
        policy = create_policy(args.policy)
        stack.callback(policy.close)
        cameras = {}
        for role, open_camera in workcell.cameras.items():
            cameras[role] = open_camera()
            stack.callback(cameras[role].close)
        with contextlib.ExitStack() as passive:
            arms = {}
            for side, arm in workcell.arms.items():
                arms[side] = (
                    SimulatedArm(arm.rest_q, workcell.rest_grip)
                    if args.dry_run
                    else arm.open_passive(workcell.rest_grip)
                )
                passive.callback(arms[side].close)
            warm_up(workcell, policy, cameras, arms, kinematics, args.prompt, args.max_wait_s, args.rtc_lead)
        operator = args.operator() if args.operator else None
        if operator is not None:
            stack.callback(operator.close)
        robots = {}
        for side, arm in workcell.arms.items():
            robots[side] = SimulatedArm(arm.rest_q, workcell.rest_grip) if args.dry_run else arm.open()
            stack.callback(robots[side].close)
        drive(
            workcell,
            policy,
            robots,
            kinematics,
            cameras,
            args.prompt,
            args.seconds,
            args.max_wait_s,
            args.out,
            args.rtc_lead,
            operator,
        )


def observe(
    tick: int, frames: Mapping[str, np.ndarray], states: Mapping[str, JointState], kinematics: Mapping[str, Kinematics]
) -> Observation:
    t = time.monotonic()
    poses = {side: kinematics[side].fk(state.q) for side, state in states.items()}
    return Observation(tick, t, frames, states, poses)


def warm_up(
    workcell: Workcell,
    policy: Policy,
    cameras: Mapping[str, Camera],
    arms: Mapping[str, Robot],
    kinematics: Mapping[str, Kinematics],
    prompt: str,
    max_wait_s: float,
    lead: int,
) -> None:
    envelopes = {side: arm.safety for side, arm in workcell.arms.items()}
    deadline = time.monotonic() + max_wait_s
    while True:
        frames = {role: camera.read() for role, camera in cameras.items()}
        states = {side: arm.read() for side, arm in arms.items()}
        queue = CommandQueue(states, kinematics, envelopes, lead)
        request = queue.request(prompt, (observe(0, frames, states, kinematics),))
        try:
            policy.prepare(request)
            return
        except PolicyNotReady as error:
            if time.monotonic() + error.retry_after_s >= deadline:
                raise TimeoutError(f"model not ready after {max_wait_s:g} seconds") from error
            time.sleep(error.retry_after_s)


def drive(
    workcell: Workcell,
    policy: Policy,
    robots: Mapping[str, Robot],
    kinematics: Mapping[str, Kinematics],
    cameras: Mapping[str, Camera],
    prompt: str,
    seconds: float,
    max_wait_s: float,
    out: Path,
    lead: int = MAX_LEAD,
    operator: Operator | None = None,
) -> None:
    envelopes = {side: arm.safety for side, arm in workcell.arms.items()}
    controller = Controller(robots, kinematics, envelopes)
    steering = {side: arm.kinematics() for side, arm in workcell.arms.items()} if operator is not None else {}
    log = RunLog(out, tuple(robots), prompt)
    recorder = MotionRecorder(out / "video", tuple(cameras), log.started)
    stop = threading.Event()
    latest: tuple[float, dict[str, np.ndarray]] = (0.0, {})

    def watch() -> None:
        nonlocal latest
        while not stop.is_set():
            frames = {role: camera.read().copy() for role, camera in cameras.items()}
            captured = time.monotonic()
            latest = captured, frames
            recorder.offer(frames, captured)
            if operator is not None:
                operator.observe(frames)

    capture = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clank-camera")
    planner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clank-policy")
    observer = capture.submit(watch) if cameras else None
    ends = None
    waiting = log.started
    last_frame = 0.0
    reset: Future[None] | None = None
    next_start = log.started

    def sample() -> dict[str, JointState]:
        if observer is not None and observer.done():
            observer.result()
            raise RuntimeError("the camera loop stopped")
        readings = controller.read()
        recorder.note_arms(time.monotonic(), readings)
        return readings

    def episode() -> None:
        nonlocal ends, waiting, last_frame
        readings = sample()
        queue = CommandQueue(readings, kinematics, envelopes, lead)
        controller.send(queue.current, queue.current, 1.0, time.monotonic())
        epoch = time.monotonic()
        log.command(0, controller.sent, readings)
        history: list[Observation] = []
        pending: Future[Answer] | None = None
        request: RTC | None = None
        while ends is None or time.monotonic() < ends:
            if operator is not None and operator.driving:
                raise EpisodeReset("the operator took over")
            tick = queue.tick
            phase = tick % HORIZON
            if phase == 0 or phase in FRAME_OFFSETS:
                captured, frames = latest
                if cameras and (captured <= last_frame or time.monotonic() - captured > FRAME_OFFSETS[0] * DT):
                    raise EpisodeReset(f"no fresh camera set at tick {tick}")
                last_frame = captured
                history.append(observe(tick, frames, readings, kinematics))
            if phase == 0 and (ends is None or epoch + (tick + lead) * DT < ends):
                request = queue.request(prompt, tuple(history))
                history.clear()
                pending = planner.submit(predict, policy, request, queue.seed, kinematics, envelopes)
                log.stats["policy_calls"] += 1
            count = substeps(tick + 1)
            for i in range(1, count + 1):
                fraction = i / count
                due = epoch + (tick + fraction) * DT
                if ends is not None and due >= ends:
                    return
                sleep_until(due)
                readings = sample()
                if queue.next_row is None:
                    if pending is None or request is None or not pending.done():
                        raise EpisodeReset(f"missed handoff at tick {tick + 1}")
                    answer = pending.result()
                    if answer.ready > due:
                        raise EpisodeReset(f"late plan for tick {tick + 1}")
                    queue.append(answer.plan)
                    log.chunk(request, answer, epoch)
                    pending = None
                    waiting = None
                    if ends is None and not answer.holding:
                        ends = due + seconds
                        print(f"the model drives the arms for {seconds:g} s", flush=True)
                    elif ends is None and due - log.started > max_wait_s:
                        raise TimeoutError("the policy did not finish its first decision")
                target = queue.next_row
                if target is None:
                    raise RuntimeError("empty plan after handoff")
                controller.send(queue.current, target, fraction, due)
                log.command(tick + 1 if i == count else -1, controller.sent, readings, target if i == count else None)
            queue.advance()

    def takeover(operator: Operator) -> None:
        nonlocal ends, waiting, last_frame
        row = CommandQueue(controller.sent, steering, envelopes).current
        epoch, tick = time.monotonic(), 0
        log.stats["operator_episodes"].append(log.episode)
        try:
            while operator.driving:
                tools = {side: (command.pose, command.grip) for side, command in row.items()}
                target = follow(row, operator.target(tools), steering, envelopes)
                count = substeps(tick + 1)
                for i in range(1, count + 1):
                    due = epoch + (tick + i / count) * DT
                    sleep_until(due)
                    readings = sample()
                    controller.send(row, target, i / count, due)
                    log.command(tick + 1 if i == count else -1, controller.sent, readings, target if i == count else None)
                row, tick = target, tick + 1
        finally:
            waiting = last_frame = time.monotonic()
            log.episode += 1
            if ends is not None:
                ends += waiting - epoch

    try:
        while ends is None or time.monotonic() < ends:
            if operator is not None and operator.driving:
                with contextlib.suppress(EpisodeReset):
                    takeover(operator)
                continue
            now = time.monotonic()
            if waiting is not None and now - waiting > (max_wait_s if ends is None else PLAN_GAP_S):
                raise TimeoutError("no usable RTC handoff while holding position")
            if now < next_start or (reset is not None and not reset.done()) or (cameras and latest[0] <= last_frame):
                readings = sample()
                controller.hold()
                log.command(-1, controller.sent, readings)
                sleep_until(now + 1 / CONTROL_HZ)
                continue
            if reset is not None:
                reset.result()
                reset = None
            try:
                episode()
                break
            except (EpisodeReset, PolicyNotReady) as error:
                now = time.monotonic()
                if waiting is None:
                    waiting = now
                log.stats["resets"].append([now - log.started, str(error)])
                print(f"holding for a fresh RTC episode ({error})", flush=True)
                log.episode += 1
                last_frame = now
                next_start = now + (error.retry_after_s if isinstance(error, PolicyNotReady) else DT)
                reset = planner.submit(policy.reset_episode)
    finally:
        stop.set()
        try:
            park(workcell, robots)
        finally:
            capture.shutdown(wait=True)
            planner.shutdown(wait=True, cancel_futures=True)
            log.close(recorder)
    if observer is not None:
        observer.result()


def park(workcell: Workcell, robots: Mapping[str, Robot]) -> None:
    start = {side: robot.read() for side, robot in robots.items()}
    rest = {side: np.array(workcell.arms[side].rest_q) for side in robots}
    park_s = max([PARK_S, *(workcell.arms[side].safety.travel_s(start[side].q, rest[side]) for side in robots)])
    print(f"returning the arms to rest over {park_s:.1f} s", flush=True)
    began = time.monotonic()
    alpha = 0.0
    while alpha < 1.0:
        time.sleep(1.0 / PARK_HZ)
        alpha = min((time.monotonic() - began) / park_s, 1.0)
        for side, robot in robots.items():
            origin = start[side]
            robot.command(
                (1 - alpha) * origin.q + alpha * rest[side], origin.grip + alpha * (workcell.rest_grip - origin.grip)
            )
    time.sleep(0.5)


if __name__ == "__main__":
    main()
