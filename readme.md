# Clank

> New issues and PRs from new contributors are auto-closed by default.

Clank is a minimal, extensible robot-use harness that you can make your own.

Pose chunks in, joint commands out, for any robot with a URDF. Clank runs real-time chunking (RTC) at 30 Hz.
Each policy receives the next 1–12 scheduled tool poses and gripper targets and returns 18 new rows per arm.
Clank applies workspace limits, inverse kinematics, joint speed limits and filtering before committing commands.

`--rtc-lead` sets the number of committed ticks (default 12). A missed handoff starts a fresh episode from a
measured hold. `--dry-run` uses simulated arms at rest and the workcell's cameras. Hosted inference still runs.

Providers implement `prepare(rtc)`, `infer(rtc)`, `reset_episode()` and `close()`. The first request captures tick 0.
Every 18 ticks, `infer` receives four new observations and the commands already queued. Return one chunk per arm
starting at `rtc.first_tick`. The plan must be ready before the first servo sample after the committed ticks.

`abstract/verne/v0.5` requires an RTC-capable `abstract-client` (0.6 or newer), left and right arms, and
cameras named `overhead`, `wrist_l` and `wrist_r`. Like other policies, it uses the workcell's arms by default.

Ask claude for help

Apache-2.0. See [LICENSE](LICENSE).

## Native Quest control

The station calls [serve](clank/quest.py) with its existing controller, three cameras, local
[interlocks](clank/teleop.py), a local stop function and one authenticated connection. The transport
is supplied by the station and must implement `clank.quest.Connection`.

```python
from clank.quest import serve

serve(controller, cameras, interlocks, stop, connection)
```

Use only in the foreground loop of an already supervised, powered station. The station must
exclude all other writers, provide fresh monotonic measurements of power, readiness, the
independent watchdog, emergency stop and standstill, and change the boot ID on restart.
Each arm verifies its own motor feedback. Each camera supplies a frame number, monotonic
capture time and BGR image from `read_timed()` for `overhead`, `wrist_l` and `wrist_r`.

`stop()` must locally inhibit motion and leave both arms supported. Remote control never opens,
parks, powers down or closes an arm. A stopped arm needs fresh measured confirmation before
handback. An unconfirmed stop or a motor fault during control blocks further writes on this
controller. Investigate locally before resuming. A stalled process cannot run its own timeout.

Hardware qualification is pending. Verify the independent stop with outputs inhibited before
any attended motor test. This interface supplies no default safety signals or unattended mode.

## Star History

<a href="https://www.star-history.com/?repos=abstractpbc%2Fclank&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=abstractpbc/clank&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=abstractpbc/clank&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=abstractpbc/clank&type=date&legend=top-left" />
 </picture>
</a>
