# 02 — Pendulum with Sensors

Extends the simple pendulum model with joint-velocity and 3-axis accelerometer sensors. Demonstrates how to read multi-channel sensor data from `sensordata[]` by name lookup.

## What it does

- Adds `jointvel` and `accelerometer` sensors to the pendulum bob
- `sim/sensors.py` reads `qpos_hinge`, `qvel_hinge`, and `acc_bob` by sensor ID at each step
- `scripts/view_scene.py` opens the interactive MuJoCo viewer

## Sensor outputs

| Sensor | Type | Dim |
|--------|------|-----|
| `qpos_hinge` | Joint position (rad) | 1 |
| `qvel_hinge` | Joint velocity (rad/s) | 1 |
| `acc_bob` | 3-axis accelerometer (m/s²) | 3 |

## Run

```bash
python sim/sensors.py          # headless, prints sensor readings every 50 steps
python scripts/view_scene.py   # interactive viewer
```

## Requirements

```
mujoco >= 3.1
numpy
```
