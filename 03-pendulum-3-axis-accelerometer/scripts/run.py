from pathlib import Path
import time, math
import numpy as np
import mujoco, mujoco.viewer

XML = str((Path(__file__).resolve().parents[1] / "assets" / "pendulum.xml"))
model = mujoco.MjModel.from_xml_path(XML)
data  = mujoco.MjData(model)

# --- find hinge indices ---
jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hinge")
if jid < 0:
    raise RuntimeError("Joint 'hinge' not found")
qi = model.jnt_qposadr[jid]   # index into qpos
vi = model.jnt_dofadr[jid]    # index into qvel

# --- set EXACT initial condition: horizontal, zero velocity ---
data.qpos[qi] = math.pi/2      # +90 degrees about Y -> rod along +X (horizontal)
data.qvel[vi] = 0.0
mujoco.mj_forward(model, data) # IMPORTANT: recompute derived quantities

print(f"Initial q (rad): {data.qpos[qi]:+.3f} (should be +{math.pi/2:.3f})")

with mujoco.viewer.launch_passive(model, data) as viewer:
    # 1) SHOW the horizontal pose BEFORE any stepping, so you can see it
    start = time.time()
    while time.time() - start < 1.0 and viewer.is_running():
        viewer.sync()          # render current (un-stepped) state

    # 2) now free-swing with NO motor torque
    k = 0
    while viewer.is_running():
        data.ctrl[0] = 0.0     # passive
        mujoco.mj_step(model, data)
        if k % 50 == 0:
            print(f"step {k:05d} | q={data.qpos[qi]:+.3f} rad")
        k += 1
        viewer.sync()
