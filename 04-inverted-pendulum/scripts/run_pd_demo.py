# run_pd_demo.py
import logging
import argparse
import os
import time
import numpy as np
import mujoco
from mujoco import viewer

from sim.env import InvertedPendulumEnv
from sim.controllers import pd

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

def run_viewer_loop(env, logger, args):
    with viewer.launch_passive(env.m, env.d) as v:
        obs = env.reset(randomize_physics=True, small_init=args.init_deg)
        ep_ret, ep_steps, ep_id = 0.0, 0, 0
        last_wall = time.perf_counter()

        while v.is_running():
            theta, theta_dot = obs

            if args.no_controller:
                u = 0.0
            else:
                u = pd(env.d, env.q_idx, env.v_idx,
                       kp=args.kp, kd=args.kd, q_target=0.0)

            obs, r, done, info = env.step(u)
            ep_ret += r
            ep_steps += 1

            v.sync()

            if args.realtime or args.slowmo != 1.0:
                # pace by slowmo * dt  (slowmo>1 slows more)
                target = env.time_step * max(1.0, args.slowmo if not args.realtime else args.slowmo)
                now = time.perf_counter()
                elapsed = now - last_wall
                if elapsed < target:
                    time.sleep(target - elapsed)
                last_wall = time.perf_counter()

            if ep_steps % 50 == 0 or done:
                logger.info(
                    "ep=%d step=%4d | theta=%6.2f deg | theta_dot=% .3f | u=% .3f | r=%.3f | fell=%s",
                    ep_id, ep_steps, info["theta_deg"], info["theta_dot"], float(u), r, info["fell"],
                )

            if done:
                logger.info(
                    "EP %d END | return=%.3f | steps=%d | fell=%s | truncated=%s",
                    ep_id, ep_ret, ep_steps, info["fell"], info["truncated"]
                )
                obs = env.reset(randomize_physics=True, small_init=args.init_deg)
                ep_ret, ep_steps = 0.0, 0
                ep_id += 1

def run_headless(env, logger, args):
    for ep in range(args.episodes):
        obs = env.reset(randomize_physics=True, small_init=args.init_deg)
        ep_ret = 0.0
        for t in range(env.episode_len):
            theta, theta_dot = obs
            if args.no_controller:
                u = 0.0
            else:
                u = pd(env.d, env.q_idx, env.v_idx, kp=args.kp, kd=args.kd, q_target=0.0)
            obs, r, done, info = env.step(u)
            ep_ret += r
            if t % 50 == 0 or done:
                logger.info(
                    "step=%4d | theta=%6.2f deg | theta_dot=% .3f | u=% .3f | r=%.3f | fell=%s",
                    t, info["theta_deg"], info["theta_dot"], float(u), r, info["fell"],
                )
            if done:
                logger.info(
                    "EPISODE END | return=%.3f | steps=%d | fell=%s | truncated=%s",
                    ep_ret, t + 1, info["fell"], info["truncated"]
                )
                break
        logger.info("Episode %d return = %.3f", ep, ep_ret)

if __name__ == "__main__":
    setup_logging()
    logger = logging.getLogger("demo")

    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true", help="Open interactive viewer (auto-resets)")
    parser.add_argument("--realtime", action="store_true", help="Pace to ~real-time (env dt)")
    parser.add_argument("--slowmo", type=float, default=1.0, help="Slowdown factor (>1.0 slows more)")
    parser.add_argument("--episodes", type=int, default=3, help="Headless only")
    parser.add_argument("--fall-deg", dest="fall_deg", type=float, default=110.0, help="Fall threshold in degrees")    
    parser.add_argument("--init-deg", type=float, default=25.0, help="Initial tilt range ±deg")
    parser.add_argument("--kp", type=float, default=25.0, help="PD Kp")
    parser.add_argument("--kd", type=float, default=3.0, help="PD Kd")
    parser.add_argument("--no-controller", action="store_true", help="Apply zero torque (watch it fall)")
    args = parser.parse_args()

    if args.render:
        os.environ.setdefault("MUJOCO_GL", "glfw")

    env = InvertedPendulumEnv(
        xml_path="assets/inverted_pendulum.xml",
        seed=42,
        episode_len=1000,
        fall_thresh=np.deg2rad(args.fall_deg)  # <-- change threshold
    )

    if args.render:
        run_viewer_loop(env, logger, args)
    else:
        run_headless(env, logger, args)
