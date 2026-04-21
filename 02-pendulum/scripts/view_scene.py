from pathlib import Path
import math, time
import mujoco
import mujoco.viewer

# Path to the XML: project_root/assets/pendulum.xml
xml = str((Path(__file__).resolve().parents[1] / "assets" / "pendulum.xml"))
model = mujoco.MjModel.from_xml_path(xml)  # compile MJCF into a model
data  = mujoco.MjData(model)               # runtime state buffers

# Real-time passive viewer: you step, viewer renders/syncs to real time
t0 = time.time()
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # Drive hinge with a small sinusoidal torque (amplitude 0.5 N·m, 0.5 Hz)
        t = time.time() - t0
        data.ctrl[0] = 0.5 * math.sin(2 * math.pi * 0.5 * t)

        mujoco.mj_step(model, data)  # advance physics by model.opt.timestep
        viewer.sync()                 # block so sim runs ~real-time
