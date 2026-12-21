import json
import sys
import unittest
from concurrent.futures import Future
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from clank.ai import EpisodeReset, create_policy
from clank.ai.protocols.recording import RecordingPolicy
from clank.control import CONTROL_HZ, Controller, predict, substeps
from clank.kinematics import Kinematics
from clank.metal import Box, Envelope
from clank.run import SimulatedArm, drive, main
from clank.trajectory import DT, CommandQueue, follow, plan
from clank.types import (
    HORIZON,
    HZ,
    MAX_LEAD,
    Hold,
    JointChunk,
    JointState,
    Observation,
    PoseChunk,
)


class Slide:
    def require_limits(self, q):
        if q.shape != (1,) or not np.all(np.abs(q) <= 1):
            raise ValueError("joint limit")

    def fk(self, q):
        pose = np.eye(4)
        pose[0, 3] = q[0]
        return pose

    def ik_step(self, q, target, dt, turn_cost=1.0):
        return target[:1, 3].copy()


SIDES = ("left", "right")
KINEMATICS = {side: Slide() for side in SIDES}
LIMITS = {s: Envelope((0.3,), Box((-0.1, -1, -1), (0.1, 1, 1))) for s in SIDES}
STATES = {s: JointState(0, np.zeros(1), 1.0) for s in SIDES}


def observation(tick, arms=KINEMATICS):
    states = {side: STATES[side] for side in arms}
    return Observation(tick, tick / HZ, {}, states, {s: arms[s].fk(states[s].q) for s in arms})


def reply(first, grip=0.0):
    chunks = {}
    for side, x in zip(SIDES, (-0.5, 0.5), strict=True):
        poses = np.tile(np.eye(4), (HORIZON, 1, 1))
        poses[:, 0, 3] = x
        chunks[side] = PoseChunk(first, poses, np.full(HORIZON, grip))
    return chunks


class Clock:
    now = 100.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class ScheduleTests(unittest.TestCase):
    def test_prefix_uses_forward_kinematics_of_the_limited_commands(self):
        with TemporaryDirectory() as folder:
            urdf = Path(folder) / "slide.urdf"
            urdf.write_text(
                '<robot name="slide"><link name="base"/><link name="tip"/>'
                '<joint name="x" type="prismatic"><parent link="base"/><child link="tip"/>'
                '<axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="10" velocity="1"/>'
                "</joint></robot>"
            )
            slide = Kinematics(urdf, ("x",), "tip", (0.0, 0.0, 0.0), np.eye(3), (0.0,), 0.001)
        arms, envelopes = {"right": slide}, {"right": LIMITS["right"]}
        queue = CommandQueue({"right": STATES["right"]}, arms, envelopes)
        queue.append(plan(13, queue.seed, {"right": reply(13)["right"]}, arms, envelopes))
        for _ in range(HORIZON):
            queue.advance()
        prefix = queue.request("move", tuple(observation(t, arms) for t in (4, 9, 13, 18))).committed["right"]
        self.assertGreater(prefix.T_base_tcp[0, 0, 3], 0.0)
        self.assertLessEqual(prefix.T_base_tcp[-1, 0, 3], 0.1)
        for pose in prefix.T_base_tcp:
            before = queue.current["right"]
            queue.advance()
            command = queue.current["right"]
            self.assertLessEqual(envelopes["right"].travel_s(before.q, command.q), DT)
            np.testing.assert_array_equal(pose, slide.fk(command.q))

    def test_opening_and_continuation_for_every_lead(self):
        for lead in range(1, MAX_LEAD + 1):
            with self.subTest(lead=lead):
                queue = CommandQueue(STATES, KINEMATICS, LIMITS, lead)
                opening = queue.request("move", (observation(0),))
                self.assertEqual(opening.first_tick, lead + 1)
                first = plan(opening.first_tick, queue.seed, reply(lead + 1, 1.0), KINEMATICS, LIMITS)
                queue.append(first)
                for i in range(1, HORIZON + 1):
                    queue.advance()
                    for side in SIDES:
                        if i <= lead:
                            np.testing.assert_array_equal(queue.current[side].q, STATES[side].q)
                        else:
                            self.assertTrue(queue.current[side].clamped)
                request = queue.request("move", tuple(observation(t) for t in (4, 9, 13, 18)))
                self.assertEqual(request.first_tick, 19 + lead)
                self.assertTrue(first.rows[0]["left"].slowed)
                self.assertLess(abs(first.rows[0]["left"].q[0]), LIMITS["left"].speed_limit[0] * DT)
                with self.assertRaises(ValueError):
                    request.committed["left"].grip[0] = 0.2
                second = plan(request.first_tick, queue.seed, reply(request.first_tick), KINEMATICS, LIMITS)
                queue.append(second)
                for i in range(lead):
                    queue.advance()
                    for side in SIDES:
                        actual = queue.current[side]
                        expected = request.committed[side]
                        np.testing.assert_array_equal(KINEMATICS[side].fk(actual.q), expected.T_base_tcp[i])
                        self.assertEqual(actual.grip, expected.grip[i])
                        self.assertEqual(actual.grip, 1.0)
                queue.advance()
                self.assertEqual(queue.tick, request.first_tick)
                self.assertEqual(queue.current["left"].grip, 0.0)

    def test_bad_plans_leave_both_arms_untouched(self):
        queue = CommandQueue(STATES, KINEMATICS, LIMITS)
        good = reply(13)
        bad = good["right"]
        invalid = [
            {"left": good["left"]},
            dict(good, right=replace(bad, first_tick=12)),
            dict(good, right=replace(bad, grip=np.ones(17))),
            dict(good, right=replace(bad, grip=np.full(18, np.nan))),
            dict(good, right=replace(bad, grip=np.zeros(18, dtype=complex))),
            dict(good, right=replace(bad, T_base_tcp=np.zeros((18, 4, 4)))),
            dict(good, right=JointChunk(13, np.ones((18, 1)), bad.grip)),
            dict(good, right=JointChunk(13, np.zeros((18, 1), dtype=complex), bad.grip)),
        ]
        for chunks in invalid:
            with self.assertRaises(ValueError):
                plan(13, queue.seed, chunks, KINEMATICS, LIMITS)
        prepared = plan(13, queue.seed, good, KINEMATICS, LIMITS)
        with self.assertRaises(ValueError):
            queue.append(replace(prepared, first_tick=14))
        with self.assertRaises(ValueError):
            queue.append(replace(prepared, rows=(*prepared.rows[:-1], {})))
        queue.append(prepared)
        with self.assertRaises(ValueError):
            queue.append(prepared)
        for _ in range(MAX_LEAD):
            queue.advance()
            self.assertEqual([row.grip for row in queue.current.values()], [1.0, 1.0])

    def test_clock_and_capture_checks(self):
        self.assertEqual(sum(substeps(tick) for tick in range(1, HZ + 1)), CONTROL_HZ)
        for lead in (0, True, MAX_LEAD + 1):
            with self.assertRaises(ValueError):
                CommandQueue(STATES, KINEMATICS, LIMITS, lead)
        queue = CommandQueue(STATES, KINEMATICS, LIMITS)
        with self.assertRaises(ValueError):
            queue.request("move", (observation(1),))
        queue.advance()
        with self.assertRaises(RuntimeError):
            queue.request("move", (observation(0),))

    def test_invalid_initial_state_is_never_sent_as_a_hold(self):
        for q, grip in ((np.nan, 1), (2.0, 1), (0.2, 1), (0.0, -1), (0.0, np.nan)):
            with self.subTest(q=q, grip=grip):
                robots = {side: Mock() for side in SIDES}
                robots["left"].read.return_value = STATES["left"]
                robots["right"].read.return_value = JointState(0, np.array([q]), grip)
                with self.assertRaises(ValueError):
                    Controller(robots, KINEMATICS, LIMITS)
                for robot in robots.values():
                    robot.command.assert_not_called()

    def test_controller_rejects_a_missed_tick_before_commanding_either_arm(self):
        robots = {side: Mock() for side in SIDES}
        for side in SIDES:
            robots[side].read.return_value = STATES[side]
        controller = Controller(robots, KINEMATICS, LIMITS)
        row = CommandQueue(STATES, KINEMATICS, LIMITS).current
        too_far = dict(row, right=replace(row["right"], q=np.array([0.05])))
        with patch("clank.control.time.monotonic", return_value=0), self.assertRaisesRegex(EpisodeReset, "speed"):
            controller.send(row, too_far, 1, DT)
        with patch("clank.control.time.monotonic", return_value=3 * DT), self.assertRaisesRegex(EpisodeReset, "missed"):
            controller.send(row, row, 1, DT)
        for robot in robots.values():
            robot.command.assert_not_called()

    def test_hold_freezes_the_last_planned_joints_and_filter_state(self):
        queue = CommandQueue(STATES, KINEMATICS, LIMITS)
        queue.append(plan(13, queue.seed, reply(13), KINEMATICS, LIMITS))
        for _ in range(HORIZON):
            queue.advance()
        request = queue.request("move", tuple(observation(t) for t in (4, 9, 13, 18)))
        policy = Mock()
        policy.infer.return_value = Hold(request.first_tick)
        with patch.object(Slide, "ik_step", side_effect=AssertionError):
            answer = predict(policy, request, queue.seed, KINEMATICS, LIMITS)
        self.assertTrue(answer.holding)
        for side, last in queue.seed.items():
            self.assertNotEqual(last.q[0], last.stage1[0])
            for row in answer.plan.rows:
                np.testing.assert_array_equal(row[side].q, last.q)
                np.testing.assert_array_equal(row[side].stage1, last.q)
                self.assertEqual(row[side].grip, last.grip)

    @unittest.skipUnless(find_spec("cv2"), "requires clank[nerve]")
    def test_nerve_holds_while_thinking_then_continues_across_chunks(self):
        from clank.ai.protocols.nerve import NervePolicy
        from clank.ai.protocols.nerve.llm import Call, Turn

        policy = NervePolicy({"think_s": 10}, Mock())
        self.addCleanup(policy.close)
        pending = Future()
        queue = CommandQueue(STATES, KINEMATICS, LIMITS)
        with patch.object(policy, "_ask", return_value=pending) as ask:
            for tick in (0, 18, 36):
                if tick == 18:
                    call = Call("a", "grip", {"arm": "left", "aperture": 0.0, "seconds": 1.0})
                    pending.set_result(Turn("assistant", "", calls=(call,)))
                ticks = (0,) if not tick else (tick - 14, tick - 9, tick - 5, tick)
                request = queue.request("move", tuple(observation(t) for t in ticks))
                answer = predict(policy, request, queue.seed, KINEMATICS, LIMITS)
                self.assertEqual(answer.holding, tick == 0)
                self.assertAlmostEqual(answer.plan.rows[-1]["left"].grip, {0: 1.0, 18: 0.4, 36: 0.0}[tick])
                self.assertEqual(answer.plan.rows[-1]["right"].grip, 1.0)
                queue.append(answer.plan)
                for _ in range(HORIZON):
                    queue.advance()
            ask.assert_called_once()

    def test_missed_handoff_discards_old_work_and_starts_from_a_hold(self):
        class Stream:
            def __init__(self):
                self.requests = []
                self.resets = 0

            def infer(self, request):
                self.requests.append(request)
                return reply(request.first_tick, 0.2 if len(self.requests) == 2 else 0.8)

            def reset_episode(self):
                self.resets += 1

        def submit(fn, *args):
            future = Future()
            if fn.__name__ == "watch":
                return future
            result = fn(*args)
            if fn is predict and len(stream.requests) == 2:
                result = replace(result, ready=result.ready + 1)
            future.set_result(result)
            return future

        clock, stream = Clock(), Stream()
        workcell = SimpleNamespace(arms={s: SimpleNamespace(safety=LIMITS[s]) for s in SIDES})
        robots = {s: SimulatedArm((0.0,), 1.0) for s in SIDES}
        with (
            TemporaryDirectory() as folder,
            patch("clank.run.time", clock),
            patch("clank.control.time", clock),
            patch("clank.recorder.time", clock),
            patch("clank.run.ThreadPoolExecutor") as executor,
            patch("clank.run.park") as park,
        ):
            executor.return_value.submit.side_effect = submit
            drive(workcell, stream, robots, KINEMATICS, {}, "move", 2.0, 4.0, Path(folder))
            park.assert_called_once()
            self.assertEqual([r.capture_tick for r in stream.requests[:3]], [0, 18, 0])
            self.assertEqual(stream.requests[1].frame_ticks, (4, 9, 13, 18))
            self.assertEqual(stream.resets, 1)
            stats = json.loads((Path(folder) / "stats.json").read_text())
            self.assertEqual(len(stats["resets"]), 1)
            with np.load(Path(folder) / "log.npz") as log:
                for side in SIDES:
                    commands = log[f"{side}_commanded"]
                    self.assertGreaterEqual(commands[:, 1].min(), 0.8)
                    reset = commands[(log["episode"] == 1) & (log["tick"] == 0)][0]
                    self.assertNotEqual(reset[0], 0.0)
                    np.testing.assert_array_equal(stream.requests[2].committed[side].T_base_tcp[:, 0, 3], reset[0])
                    for i, tick in enumerate(log["chunk_first_tick"]):
                        use = (
                            (log["episode"] == log["chunk_episode"][i])
                            & (log["tick"] >= tick - MAX_LEAD)
                            & (log["tick"] < tick)
                        )
                        np.testing.assert_array_equal(commands[use, 0], log[f"{side}_prefix_poses"][i, :, 0, 3])
                        np.testing.assert_array_equal(commands[use, 1], log[f"{side}_prefix_grip"][i])

    def test_an_operator_target_out_of_reach_slows_and_stops_the_arm_without_ending_the_run(self):
        envelopes = {"left": Envelope((0.3,), None)}
        arms = {"left": KINEMATICS["left"]}
        far = np.eye(4)
        far[0, 3] = 5.0
        row = CommandQueue({"left": STATES["left"]}, arms, envelopes).current
        with self.assertRaisesRegex(RuntimeError, "exceeds"):
            chunk = PoseChunk(1, np.tile(far, (HORIZON, 1, 1)), np.ones(HORIZON))
            plan(1, row, {"left": chunk}, arms, envelopes)
        for _ in range(200):
            before, row = row, follow(row, {"left": (far, 0.5)}, arms, envelopes)
            self.assertLessEqual(row["left"].q[0] - before["left"].q[0], 0.3 * DT)
        self.assertGreater(row["left"].q[0], 0.98)
        self.assertIs(follow(row, {"left": (far, 0.5)}, arms, envelopes)["left"], row["left"])
        back = follow(row, {"left": (np.eye(4), 0.5)}, arms, envelopes)
        self.assertIsNot(back["left"], row["left"])

    def test_an_operator_takes_over_from_a_stuck_policy_and_hands_back(self):
        clock = Clock()
        requests = []

        class Stuck(Future):
            def done(self):
                return not person.driving

        class Person:
            @property
            def driving(self):
                return 101.0 <= clock.now < 103.0

            def target(self, tools):
                target = {side: (pose.copy(), 0.25) for side, (pose, _) in tools.items()}
                target["left"][0][0, 3] = 0.05
                return target

        def submit(fn, *args):
            future = Stuck() if person.driving else Future()
            future.set_result(fn(*args))
            return future

        def infer(request):
            requests.append(clock.now)
            return reply(request.first_tick)

        person, policy = Person(), Mock(infer=infer)
        solvers = {s: Mock(wraps=Slide()) for s in SIDES}
        workcell = SimpleNamespace(
            arms={s: SimpleNamespace(safety=LIMITS[s], kinematics=lambda s=s: solvers[s]) for s in SIDES}
        )
        robots = {s: SimulatedArm((0.0,), 1.0) for s in SIDES}
        with (
            TemporaryDirectory() as folder,
            patch("clank.run.time", clock),
            patch("clank.control.time", clock),
            patch("clank.recorder.time", clock),
            patch("clank.run.ThreadPoolExecutor") as executor,
            patch("clank.run.park"),
        ):
            executor.return_value.submit.side_effect = submit
            drive(workcell, policy, robots, KINEMATICS, {}, "move", 2.0, 4.0, Path(folder), operator=person)
            stats = json.loads((Path(folder) / "stats.json").read_text())
            with np.load(Path(folder) / "log.npz") as log:
                mine = np.isin(log["episode"], stats["operator_episodes"])
                times = 100.0 + log["t"]
                self.assertEqual(stats["resets"][0][1], "the operator took over")
                self.assertAlmostEqual(times[mine][0], 101.0, delta=2 * DT)
                self.assertAlmostEqual(times[mine][-1], 103.0, delta=2 * DT)
                left = log["left_commanded"]
                self.assertLess(np.abs(np.diff(left[:, 0])).max(), 0.3 * DT)
                np.testing.assert_allclose(left[mine][-1], (0.05, 0.25), atol=1e-3)
                self.assertGreater(times[-1], 104.0)
        self.assertFalse([t for t in requests if 101.0 + DT < t < 103.0])
        self.assertTrue([t for t in requests if t >= 103.0])
        solvers["left"].ik_step.assert_called()

    def test_abstract_maps_camera_colors_and_committed_targets_in_wire_order(self):
        client = Mock()
        client.__getitem__ = Mock(return_value=Mock())
        sdk = SimpleNamespace(client=Mock(return_value=client), RTC=Mock(), EpisodeResetError=RuntimeError)
        with patch.dict(sys.modules, abstract=sdk):
            policy = create_policy("abstract/verne/v0.5")
        sdk.client.assert_called_once_with(checkpoint="verne/v0.5", embodiment="yam")
        self.addCleanup(policy.close)
        queue = CommandQueue(STATES, KINEMATICS, LIMITS, lead=3)
        frames = {role: np.array([[[1, 2, 3]]], np.uint8) for role in ("overhead", "wrist_l", "wrist_r")}
        policy.prepare(queue.request("test", (replace(observation(0), frames=frames),)))
        queue.append(plan(4, queue.seed, reply(4), KINEMATICS, LIMITS))
        for _ in range(HORIZON):
            queue.advance()
        request = queue.request("test", tuple(replace(observation(t), frames=frames) for t in (4, 9, 13, 18)))
        rows = [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.8]] * HORIZON
        answer = SimpleNamespace(first_tick=22, prefix_rows=3, dt=DT, left=rows, right=rows)
        client.get_action.return_value = answer
        chunks = policy.infer(request)
        self.assertEqual(chunks["left"].first_tick, 22)
        self.assertEqual([call.kwargs["tick"] for call in client.set_observation.call_args_list], [4, 9, 13, 18])
        rgb, measured = client.set_observation.call_args.args
        np.testing.assert_array_equal(rgb["overhead"][0, 0], [3, 2, 1])
        self.assertEqual(measured["state"]["left_eef_xyz"][0], 0.0)
        tick, frames_sent, prefix = sdk.RTC.call_args.args
        self.assertEqual((tick, frames_sent), (18, (4, 9, 13, 18)))
        for i, row in enumerate(prefix):
            self.assertEqual(len(row), 20)
            self.assertEqual(row[0], request.committed["left"].T_base_tcp[i, 0, 3])
            self.assertEqual(row[10], request.committed["right"].T_base_tcp[i, 0, 3])
        answer.first_tick = 23
        with self.assertRaises(ValueError):
            policy.infer(request)
        client.get_action.side_effect = sdk.EpisodeResetError("expired")
        with self.assertRaises(EpisodeReset):
            policy.infer(request)
        policy.reset_episode()
        client.reset_episode.assert_called_once()

    def test_verne_uses_workcell_arms_unless_dry_run_is_requested(self):
        argv = [
            "clank.run",
            "--policy",
            "abstract/verne/v0.5",
            "--workcell",
            "station",
            "--prompt",
            "move",
            "--seconds",
            "1",
            "--max-wait-s",
            "5",
            "--out",
        ]
        for dry_run in (False, True):
            with self.subTest(dry_run=dry_run), TemporaryDirectory() as folder:
                arms = {
                    side: SimpleNamespace(
                        rest_q=(0.0,),
                        kinematics=Slide,
                        safety=LIMITS[side],
                        open_passive=Mock(return_value=SimulatedArm((0.0,), 1.0)),
                        open=Mock(),
                    )
                    for side in SIDES
                }
                cameras = {role: Mock() for role in ("overhead", "wrist_l", "wrist_r")}
                workcell = SimpleNamespace(arms=arms, cameras=cameras, rest_grip=1.0)
                client = Mock()
                client.__getitem__ = Mock(return_value=Mock())
                sdk = SimpleNamespace(client=Mock(return_value=client), RTC=Mock(), EpisodeResetError=RuntimeError)
                args = [*argv, str(Path(folder) / "run")]
                if dry_run:
                    args.append("--dry-run")
                with (
                    patch.object(sys, "argv", args),
                    patch.dict(sys.modules, abstract=sdk),
                    patch("clank.run.signal.signal"),
                    patch("clank.run.load_workcell", return_value=workcell),
                    patch("clank.run.drive") as run,
                ):
                    main()
                client.__getitem__.return_value.prepare.assert_called_once_with("move")
                run.assert_called_once()
                robots = run.call_args.args[2]
                for side, arm in arms.items():
                    if dry_run:
                        arm.open_passive.assert_not_called()
                        arm.open.assert_not_called()
                        self.assertIsInstance(robots[side], SimulatedArm)
                    else:
                        arm.open_passive.assert_called_once_with(1.0)
                        arm.open.assert_called_once_with()
                        self.assertIs(robots[side], arm.open.return_value)
                        robots[side].close.assert_called_once_with()

    def test_replay_uses_sent_commands_across_episodes(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "log.npz"
            rows = np.array([[0, 1], [0.003, 1], [0.004, 1], [0.004, 1], [0.004, 1], [0.006, 0]])
            np.savez(
                path,
                t=np.arange(6) / HZ,
                tick=[0, 1, 2, -1, 0, 1],
                episode=[0, 0, 0, 1, 1, 1],
                chunk_first_tick=[1, 1],
                chunk_episode=[0, 1],
                left_commanded=rows,
                right_commanded=rows,
            )
            policy = RecordingPolicy({"recording": path})
            queue = CommandQueue(STATES, KINEMATICS, LIMITS)
            request = queue.request("move", (observation(0),))
            prepared = plan(13, queue.seed, policy.infer(request), KINEMATICS, LIMITS)
            self.assertEqual(prepared.rows[0]["left"].q[0], 0.003)
            self.assertEqual(prepared.rows[-1]["left"].q[0], 0.006)
            self.assertEqual(prepared.rows[-1]["right"].grip, 0.0)

    def test_replay_starts_with_the_first_decision_and_skips_the_initial_wait(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "log.npz"
            ticks = np.arange(33)
            commands = np.zeros((len(ticks), 2))
            commands[:31, 1] = 1.0
            commands[31:, 0] = [0.002, 0.003]
            np.savez(
                path,
                t=ticks / HZ,
                tick=ticks,
                episode=np.zeros_like(ticks),
                chunk_first_tick=[13, 31],
                chunk_episode=[0, 0],
                chunk_holding=[True, False],
                left_commanded=commands,
                right_commanded=commands,
            )
            policy = RecordingPolicy({"recording": path})
            opening = CommandQueue(STATES, KINEMATICS, LIMITS).request("move", (observation(0),))
            result = policy.infer(opening)
            np.testing.assert_array_equal(result["left"].q[:2, 0], [0.002, 0.003])
            np.testing.assert_array_equal(result["right"].grip, 0.0)


if __name__ == "__main__":
    unittest.main()
