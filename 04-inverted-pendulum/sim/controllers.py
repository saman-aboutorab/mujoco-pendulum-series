import numpy as np

def pd(d, q_idx, v_idx, kp=20.0, kd=2.0, q_target=0.0):
    """
    Simple scalar PD controller: u = -kp*(q - q_target) - kd*v
    d: MjData
    q_idx: index into qpos
    v_idx: index into qvel
    """
    q = float(d.qpos[q_idx])
    v = float(d.qvel[v_idx])
    return -kp * (q - q_target) - kd * v    