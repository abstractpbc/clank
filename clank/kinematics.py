"""Forward kinematics and differential IK for one arm, built from its URDF."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pink
import pinocchio as pin
from pink.limits import ConfigurationLimit
from pink.tasks import FrameTask, PostureTask

_TCP_FRAME = "tcp"
_QP_SOLVER = "daqp"


class Kinematics:
    def __init__(
        self,
        urdf: Path,
        joints: Sequence[str],
        tcp_link: str,
        tcp_offset: Sequence[float],
        tcp_rotation: Sequence[Sequence[float]],
        rest: Sequence[float],
        limit_tolerance_rad: float,
    ) -> None:
        """Builds the arm from its URDF, driven joints in chain order, tool frame, rest posture, limit tolerance."""
        full = pin.buildModelFromUrdf(str(urdf))
        missing = [name for name in joints if not full.existJointName(name)]
        if missing:
            raise ValueError(f"{urdf} has no joints named {missing}; it has {list(full.names[1:])}")
        locked = [full.getJointId(name) for name in full.names[1:] if name not in joints]
        model = pin.buildReducedModel(full, locked, pin.neutral(full))
        if list(model.names[1:]) != list(joints):
            raise ValueError(f"joints must follow the kinematic chain's order, {list(model.names[1:])}")
        if not model.nq == model.nv == len(joints):
            raise ValueError("every driven joint must have one degree of freedom with limits")
        if not model.existFrame(tcp_link):
            raise ValueError(f"{urdf} has no link named {tcp_link!r}")
        link_id = model.getFrameId(tcp_link)
        link = model.frames[link_id]
        rotation = np.asarray(tcp_rotation, dtype=np.float64)
        if rotation.shape != (3, 3) or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9) or not np.isclose(np.linalg.det(rotation), 1.0):
            raise ValueError(f"tcp_rotation must be a 3 x 3 rotation matrix, not {rotation.tolist()}")
        placement = link.placement * pin.SE3(rotation, np.asarray(tcp_offset, dtype=np.float64))
        self._tcp_id = model.addFrame(pin.Frame(_TCP_FRAME, link.parentJoint, link_id, placement, pin.FrameType.OP_FRAME))
        self._model = model
        # Joint position limits only: nothing caps joint speed, so a step goes as far as the target pose asks.
        self._limits = (ConfigurationLimit(model),)
        self._data = model.createData()
        self._joints = tuple(joints)
        self._tolerance = limit_tolerance_rad
        self._tcp_task = FrameTask(_TCP_FRAME, position_cost=1.0, orientation_cost=1.0)
        posture = PostureTask(cost=1e-3)
        posture.set_target(np.asarray(rest, dtype=np.float64))
        self._tasks = (self._tcp_task, posture)

    def fk(self, q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The tool pose (4, 4) in the base frame at joints `q`, thread-safe."""
        data = self._model.createData()
        pin.framesForwardKinematics(self._model, data, np.asarray(q, dtype=np.float64))
        return data.oMf[self._tcp_id].homogeneous.copy()

    def require_limits(self, q: npt.NDArray[np.float64]) -> None:
        if q.dtype.kind not in "fiu" or q.shape != (len(self._joints),) or not np.isfinite(q).all():
            raise ValueError(f"expected {len(self._joints)} finite joint positions")
        low, high = self._model.lowerPositionLimit, self._model.upperPositionLimit
        outside = (q < low - self._tolerance) | (q > high + self._tolerance)
        if np.any(outside):
            where = {name: float(q[i]) for i, name in enumerate(self._joints) if outside[i]}
            raise ValueError(f"joints past their limits by more than {self._tolerance} rad: {where}")

    def ik_step(
        self, q: npt.NDArray[np.float64], T_base_tcp: npt.NDArray[np.float64], dt: float, turn_cost: float = 1.0
    ) -> npt.NDArray[np.float64]:
        q = np.asarray(q, dtype=np.float64)
        self.require_limits(q)
        configuration = pink.Configuration(self._model, self._data, q)
        self._tcp_task.set_orientation_cost(turn_cost)
        self._tcp_task.set_target(pin.SE3(T_base_tcp[:3, :3], T_base_tcp[:3, 3]))
        # safety_break is off because a joint inside the tolerance band is allowed; the limits still bound the step.
        velocity = pink.solve_ik(
            configuration, self._tasks, dt, solver=_QP_SOLVER, limits=self._limits, safety_break=False
        )
        return configuration.integrate(velocity, dt)
