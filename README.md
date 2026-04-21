# MuJoCo Learning Series

A 9-project progression from physics basics through classical control, reinforcement learning, and robotic arm kinematics — all built on [MuJoCo](https://mujoco.org/) 3.x.

## Project Map

| # | Folder | What it covers |
|---|--------|----------------|
| 01 | `01-pendulum-simple` | MuJoCo hello-world: XML model, hinge joint, sensor stub |
| 02 | `02-pendulum` | Multi-sensor readout — joint pos/vel + 3-axis accelerometer |
| 03 | `03-pendulum-3-axis-accelerometer` | Free-swing pendulum, IMU sensor frame and specific-force analysis |
| 04 | `04-inverted-pendulum` | PD controller, shaped rewards, fall termination, physics randomisation |
| 05 | `05-gym-pendulum` | Custom Gymnasium env wrapper — bridge to RL |


## The Arc

```
01–03  Physics fundamentals      XML models, sensor data, free-body dynamics
  ↓
04–05  Classical control          PD controller, Gym API, reward shaping
```

Projects 01–05 are educational stepping stones.**


## Tech Stack

| Library | Version | Used in |
|---------|---------|---------|
| MuJoCo | 3.1–3.2.6 | All projects |
| Gymnasium | 0.29+ | 05, 06, 07 |
| Stable-Baselines3 | 2.3+ | 06, 07 |
| PyTorch | latest | 07 |
| TensorBoard | 2.17.1 | 06 |
| NumPy | 1.24–1.26 | All |

