# run_pd.py
from __future__ import annotations
import os
import numpy as np
from env_pendulum import MuJoCoPendulumEnv
from logger import CSVLogger
import time
import mujoco

# 1) Make sure the logs folder exists
os.makedirs("logs", exist_ok=True)

# PD gains
KP = 8.0
KD = 1.0

if __name__ == "__main__":
    print("[PD] Starting run_pd.py ...", flush=True)

    # 2) Verbose env prints each step; human render is optional
    env = MuJoCoPendulumEnv(render_mode="human", max_steps=600, verbose=True)
    obs, info = env.reset(seed=0)
    print(f"[PD] Reset done: q={info['q']:.3f}, qd={info['qd']:.3f}", flush=True)

    logger = CSVLogger("logs/pd_run.csv", fieldnames=[
        "t", "q", "qd", "u", "angle_err2", "vel_term", "act_term", "reward"
    ])

    t = 0
    try:
        while True:
            q  = info["q"]
            qd = info["qd"]

            # Error to upright (π) wrapped to [-π, π]
            e = ((q - np.pi + np.pi) % (2*np.pi)) - np.pi
            u = KP * (-e) + KD * (-qd)
            u = np.array([u], dtype=np.float32)

            obs, reward, terminated, truncated, info = env.step(u)
            t += 1

            logger.write({
                "t": t, "q": info["q"], "qd": info["qd"], "u": info["u"],
                "angle_err2": info["angle_err2"], "vel_term": info["vel_term"],
                "act_term": info["act_term"], "reward": reward,
            })

            if t % 50 == 0:
                print(f"[PD] t={t} q={info['q']:.3f} qd={info['qd']:.3f} u={info['u']:.3f} r={reward:.3f}", flush=True)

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


        env.close()
        print("[PD] Saved logs to logs/pd_run.csv", flush=True)
