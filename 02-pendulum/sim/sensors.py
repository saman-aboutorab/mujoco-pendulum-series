from pathlib import Path
import time
import numpy as np
import mujoco

xml = str((Path(__file__).resolve().parents[1] / "assets" / "pendulum.xml"))
model = mujoco.MjModel.from_xml_path(xml)
data  = mujoco.MjData(model)

# Helper: get start address and dimension of a sensor in data.sensordata
def sensor_adr_dim(sensor_name: str):
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
    if sid < 0:
        return None, 0
    return model.sensor_adr[sid], model.sensor_dim[sid]

adr_qpos, dim_qpos = sensor_adr_dim("qpos_hinge")
adr_qvel, dim_qvel = sensor_adr_dim("qvel_hinge")
adr_acc,  dim_acc  = sensor_adr_dim("acc_bob")

for step in range(500):
    mujoco.mj_step(model, data)

    if adr_qpos is not None and adr_qvel is not None:
        q  = float(data.sensordata[adr_qpos])                     # rad
        dq = float(data.sensordata[adr_qvel])                     # rad/s
        if step % 50 == 0:
            print(f"step {step:4d} | hinge q={q:+.3f} rad  dq={dq:+.3f} rad/s")

    if adr_acc is not None and step % 50 == 0:
        # accelerometer is 3D (x,y,z) in the site's frame
        ax, ay, az = data.sensordata[adr_acc:adr_acc+dim_acc]
        print(f"           | bob acc = [{ax:+.2f} {ay:+.2f} {az:+.2f}] m/s^2")
