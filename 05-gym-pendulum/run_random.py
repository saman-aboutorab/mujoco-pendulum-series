from __future__ import annotations
import os
import numpy as np
from env_pendulum import MuJoCoPendulumEnv
from logger import CSVLogger
import time
import mujoco

os.makedirs("logs", exist_ok=True)

if __name__ == "__main__":
    env = MuJoCoPendulumEnv(render_mode="human", max_steps=300, verbose=True)
    obs, info = env.reset(seed=42)

    logger = CSVLogger("logs/random_run.csv", fieldnames=[
        "t", "q", "qd", "u", "angle_err2", "vel_term", "act_term", "reward"
    ])

    t = 0
    done = False
    while True:
        try:
            # Random uniform torque within bounds
            u = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(u)
            t += 1

            logger.write({
                "t": t,
                "q": info["q"],
                "qd": info["qd"],
                "u": info["u"],
                "angle_err2": info["angle_err2"],
                "vel_term": info["vel_term"],
                "act_term": info["act_term"],
                "reward": reward,
            })

            if terminated or truncated:
                break

        finally:
            logger.close()
            if env.render_mode == "human" and env._viewer is not None:
                print("[VIEWER] Free-run after episode. Close window to exit.")
                env.data.ctrl[:] = 0.0
                while env._viewer.is_running():
                    mujoco.mj_step(env.model, env.data)   # advance physics
                    env._render_frame()                   # redraw
                    time.sleep(env.model.opt.timestep * 2.0)
            env.close()
            print("[PD] Saved logs to logs/pd_run.csv", flush=True)

    print("\nSaved logs to logs/random_run.csv")
