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

`--operator module:Class` lets a person take the arms over. While its `driving` is true the policy's episode ends and
`target(tools)` returns each arm's tool pose and gripper aperture 30 times a second, under the same limits. A target an
arm cannot follow holds that arm. When `driving` turns false a fresh episode starts from where the arms are, and
`stats.json` lists the operator's episodes.

Ask claude for help

Apache-2.0. See [LICENSE](LICENSE).

## Star History

<a href="https://www.star-history.com/?repos=abstractpbc%2Fclank&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=abstractpbc/clank&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=abstractpbc/clank&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=abstractpbc/clank&type=date&legend=top-left" />
 </picture>
</a>
