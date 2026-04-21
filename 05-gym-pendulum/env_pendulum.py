from __future__ import annotations
import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer 

DEFAULT_XML = os.path.join(os.path.dirname(__file__), "pendulum.xml")

class MuJoCoPendulumEnv(gym.Env):
    metadata = {"render_modes": ["human", "none"], "render_fps": 60}

    def __init__(self, xml_path: str | None = None, render_mode: str = "none", max_steps: int = 1000, verbose: bool = True):
        super().__init__()
        xml_path = xml_path or DEFAULT_XML
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # Spaces
        self.max_torque = float(self.model.actuator_ctrlrange[0,1]) if self.model.actuator_ctrlrange.size else 2.0
        self.action_space = spaces.Box(low=-self.max_torque, high=self.max_torque, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32)

        # Episode
        self.max_steps = max_steps
        self.step_count = 0
        self.verbose = verbose

        # Viewer (created lazily)
        self.render_mode = render_mode
        self._viewer = None

        # Pre-compute indices (educational)
        # MuJoCo packs qpos and qvel; hinge is DOF 0.
        self.q_idx = self.model.jnt_qposadr[0]  # index into qpos for hinge angle
        self.v_idx = self.model.jnt_dofadr[0]   # index into qvel for hinge velocity

        if self.verbose:
            print(f"[INIT] q_idx={self.q_idx}, v_idx={self.v_idx}, max_torque={self.max_torque}")

    # === Gym API ===
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.step_count = 0

        # Random small angle/velocity near downward
        q0 = self.np_random.uniform(low=-0.2, high=0.2)
        qd0 = self.np_random.uniform(low=-0.2, high=0.2)
        self.data.qpos[self.q_idx] = q0
        self.data.qvel[self.v_idx] = qd0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs()
        cost0, terms0 = self._cost_terms(q0, qd0, 0.0)
        info = self._get_info(u=0.0, cost_terms=terms0)

        if self.verbose:
            print(f"[RESET] q={self.data.qpos[self.q_idx]: .3f}, qd={self.data.qvel[self.v_idx]: .3f}")
        
        print(f"[ENV] render_mode={self.render_mode}", flush=True)

        if self.render_mode == "human":
            self._ensure_viewer()
            self._render_frame()

        return obs, info

    def step(self, action):
        self.step_count += 1
        u = float(np.clip(action[0], -self.max_torque, self.max_torque))
        self.data.ctrl[0] = u

        # Advance simulation one step
        mujoco.mj_step(self.model, self.data)

        q = float(self.data.qpos[self.q_idx])
        qd = float(self.data.qvel[self.v_idx])
        obs = self._get_obs()

        # Reward (negative cost)
        cost, terms = self._cost_terms(q, qd, u)
        reward = -cost

        # Episode bookkeeping
        terminated = False  # pendulum has no natural terminal condition
        truncated = self.step_count >= self.max_steps
        info = self._get_info(u=u, cost_terms=terms)

        if self.verbose:
            print(f"[STEP {self.step_count:04d}] q={q: .3f}, qd={qd: .3f}, u={u: .3f} | cost={cost: .4f} -> r={reward: .4f}")

        if self.render_mode == "human":
            self._render_frame()

        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            self._ensure_viewer()
            self._render_frame()

    def close(self):
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None

    # === Helpers ===
    def _get_obs(self):
        q = float(self.data.qpos[self.q_idx])
        qd = float(self.data.qvel[self.v_idx])
        return np.array([np.cos(q), np.sin(q), qd], dtype=np.float32)

    def _cost_terms(self, q: float, qd: float, u: float):
        # We want the pendulum upright (q≈π). Normalize angle around π using wrap.
        # Let e = angle_to_upright = wrap(q - π) -> in [-π, π]
        e = ((q - np.pi + np.pi) % (2*np.pi)) - np.pi
        c_th = e*e
        c_qd = 0.1 * (qd*qd)
        c_u  = 0.001 * (u*u)
        cost = c_th + c_qd + c_u
        return cost, {"angle_err2": c_th, "vel_term": c_qd, "act_term": c_u}

    def _get_info(self, u: float, cost_terms: dict):
        q = float(self.data.qpos[self.q_idx])
        qd = float(self.data.qvel[self.v_idx])
        return {
            "q": q,
            "qd": qd,
            "u": float(u),
            **cost_terms,
        }

    def _ensure_viewer(self):
        if self._viewer is None:
            try:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
                print("[VIEWER] Opened", flush=True)

            except Exception as e:
                print("[WARN] Viewer unavailable:", e)
                self.render_mode = "none"

    def _render_frame(self):
        if self._viewer is not None:
            self._viewer.sync()