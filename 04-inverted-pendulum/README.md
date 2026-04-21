# 04 — Inverted Pendulum with PD Controller

Classic control benchmark: keep a pendulum upright at θ=0 using a PD torque controller. Adds a structured `Env` class with shaped rewards, fall-termination, and physics randomisation — a stepping stone toward RL training.

## What it does

- `InvertedPendulumEnv` wraps MuJoCo with a Gym-style `reset/step` interface (without the Gymnasium dependency)
- PD controller: `u = -Kp·θ - Kd·θ̇`
- Shaped reward: `cos(θ) - 0.1·θ̇² - 0.001·u²`
- Episode terminates when `|θ| > fall_thresh` (default 60°) or after 1000 steps
- Physics randomisation at reset (masses, damping) via `sim/randomize.py`

## Run

```bash
# Interactive viewer with auto-reset
python scripts/run_pd_demo.py --render --realtime

# Headless, 3 episodes
python scripts/run_pd_demo.py --episodes 3

# Tune gains
python scripts/run_pd_demo.py --render --kp 30 --kd 5

# Watch it fall (no controller)
python scripts/run_pd_demo.py --render --no-controller
```

## Key flags

| Flag | Default | Description |
|------|---------|-------------|
| `--kp` | 25.0 | Proportional gain |
| `--kd` | 3.0 | Derivative gain |
| `--init-deg` | 25.0 | Initial tilt range ±deg |
| `--fall-deg` | 110.0 | Fall threshold |
| `--slowmo` | 1.0 | Slow-motion factor (>1 slows more) |

## Requirements

```
mujoco >= 3.1
numpy
```

## Part of a series

The reward/termination structure here feeds directly into `06-pendulum-RL` where a PPO agent replaces the hand-tuned PD gains.
