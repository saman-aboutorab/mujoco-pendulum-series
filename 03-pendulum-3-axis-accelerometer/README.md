# 03 — Pendulum 3-Axis Accelerometer

Focuses on simulating and reading a 3-axis accelerometer attached to the pendulum bob. Demonstrates how sensor frame orientation and centripetal/gravitational components mix in MuJoCo's `accelerometer` readout during free-swing motion.

## What it does

- Initialises the pendulum in a **horizontal position** (+90° from rest) with zero velocity
- Runs a passive free-swing (no motor torque) while logging per-step accelerometer readings
- Opens the interactive viewer so you can observe the initial pose before simulation starts

## Run

```bash
python scripts/run.py
```

Expected output — accelerometer values cycling through gravity + centripetal components as the bob swings:

```
Initial q (rad): +1.571 (should be +1.571)
step 00000 | q=+1.571 rad
step 00050 | q=+0.843 rad
...
```

## Requirements

```
mujoco >= 3.1
numpy
```

## Key concept

The MuJoCo `accelerometer` sensor reports specific force (not raw acceleration) in the **sensor site's local frame**, so it includes the gravity component when the bob is stationary — mimicking a real MEMS IMU.
