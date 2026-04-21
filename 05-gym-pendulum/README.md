# 05 — Gymnasium Pendulum Environment

Wraps the MuJoCo pendulum in a fully-compliant [Gymnasium](https://gymnasium.farama.org/) environment. Provides a clean API boundary for dropping in any SB3 or custom RL algorithm — bridging this series into `06-pendulum-RL`.

## What it does

- `MuJoCoPendulumEnv(gym.Env)` with standard `reset / step / render / close`
- **Observation:** `[cos θ, sin θ, θ̇]` (3-dim, matches Gymnasium Pendulum-v1 convention)
- **Action:** scalar torque clipped to `±max_torque` from the XML
- **Reward:** negative quadratic cost `-(θ_err² + 0.1·θ̇² + 0.001·u²)`
- Lazy viewer — only opens when `render_mode="human"`
- CSV logging via `logger.py`

## Run

```bash
# Activate environment
source .venv-mujoco/bin/activate
pip install -r requirements.txt

# Random policy with viewer
python run_random.py --render --realtime --slowmo 2.0 --max-steps 10000

# PD controller baseline
python run_pd.py --render --realtime --slowmo 2.0 --max-steps 10000
```

## Requirements

```
mujoco >= 3.1.5
gymnasium >= 0.29
numpy
```

## Next step

Pass `MuJoCoPendulumEnv` directly to `stable_baselines3.PPO(...)` — see `06-pendulum-RL` for the full training pipeline.
