# 01 — Simple Pendulum (MuJoCo Hello World)

Minimal MuJoCo physics simulation of a single-link pendulum. Starting point for the MuJoCo series — covers model loading, stepping the simulator, and reading a joint-position sensor.

## What it does

- Defines a pendulum (rod + bob) with a hinge joint in MuJoCo XML
- Applies a bounded torque actuator (`ctrlrange=[-2, 2]`)
- Reads joint-position sensor data from `sensordata[]`

## Structure

```
assets/pendulum.xml   # MuJoCo model: hinge joint, capsule rod, sphere bob
sim/sensors.py        # Placeholder sensor-reading utilities
```

## Requirements

```
mujoco >= 3.1
```

## Run

```bash
python -c "import mujoco; m = mujoco.MjModel.from_xml_path('assets/pendulum.xml'); print('Model loaded OK')"
```

## Part of a series

This is step 1 of a 9-project MuJoCo progression ending in PPO reinforcement learning and analytic inverse kinematics. See `06-pendulum-RL` and `08-two-link-arm` for production-level projects.
