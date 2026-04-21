import logging
import numpy as np
import mujoco
from mujoco import MjModel, MjData
from tasks.rewards import shaped_reward
from tasks.terminations import termination_on_fall
from .randomize import randomize

LOGGER = logging.getLogger(__name__)

def _angle_wrap(x):
    # keep angle roughly in [-pi, pi] for numerical sanity (optional)
    return (x + np.pi) % (2*np.pi) - np.pi

class InvertedPendulumEnv:
    """
    Minimal 1-DoF inverted pendulum:
    - qpos[hinge_idx] = theta (0 is upright)
    - qvel[hinge_idx] = theta_dot
    - ctrl[0] torque actuator at the hinge
    """

    def __init__(self, xml_path: str, seed: int = 0, episode_len=1000,
                 fall_thresh=np.deg2rad(60)):
        
        self.rng = np.random.default_rng(seed)
        self.m = MjModel.from_xml_path(xml_path)
        self.d = MjData(self.m)
        self.time_step = self.m.opt.timestep
        self.episode_len = int(episode_len)
        self.fall_thresh = float(fall_thresh)

        # One hinge joint named "hinge", one actuator named "hinge_torque"
        self.hinge_jnt = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "hinge")
        self.q_idx = self.m.jnt_qposadr[self.hinge_jnt]
        self.v_idx = self.m.jnt_dofadr[self.hinge_jnt]

        self.t = 0
        LOGGER.info("Env initialized | dt=%.4f q_idx=%d v_idx=%d",
                    self.time_step, self.q_idx, self.v_idx)
        
    def _obs(self):
        theta = float(self.d.qpos[self.q_idx])
        theta = _angle_wrap(theta)          # keep within [-pi, pi]
        theta_dot = float(self.d.qvel[self.v_idx])
        return theta, theta_dot

    def reset(self, randomize_physics=True, small_init=5.0):
        # Reset simulation state
        mujoco.mj_resetData(self.m, self.d)
        self.t = 0

        # Slight random initial tilt so PD has something to do
        theta0 = self.rng.uniform(-np.deg2rad(small_init), np.deg2rad(small_init))
        self.d.qpos[self.q_idx] = theta0
        self.d.qvel[self.v_idx] = 0.0

        changes = None
        if randomize_physics:
            changes = randomize(self.m, self.d, self.rng)

        mujoco.mj_forward(self.m, self.d)

        theta, theta_dot = self._obs()
        LOGGER.info(
            "Reset | theta0=%.3fdeg, randomize=%s%s",
            np.rad2deg(theta0),
            bool(randomize_physics),
            f", changes={changes}" if changes is not None else "",
        )
        return np.array([theta, theta_dot], dtype=np.float32)

    def step(self, u):
        # apply torque
        self.d.ctrl[0] = float(u)

        mujoco.mj_step(self.m, self.d)
        self.t += 1

        theta, theta_dot = self._obs()

        # reward shaping (edit weights as you like)
        r = shaped_reward(theta, theta_dot, u,
                          w_upright=1.0, w_vel=0.1, w_act=0.001)

        # termination
        done = termination_on_fall(theta, self.fall_thresh) or (self.t >= self.episode_len)

        info = {
            "theta_deg": float(np.rad2deg(theta)),
            "theta_dot": float(theta_dot),
            "reward_terms": {
                "upright": float(np.cos(theta)),
                "vel_pen": float(-0.1 * theta_dot**2),
                "act_pen": float(-0.001 * u**2),
            },
            "truncated": bool(self.t >= self.episode_len and not termination_on_fall(theta, self.fall_thresh)),
            "fell": bool(termination_on_fall(theta, self.fall_thresh)),
        }
        return np.array([theta, theta_dot], dtype=np.float32), float(r), bool(done), info
