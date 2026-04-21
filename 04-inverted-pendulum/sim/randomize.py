import numpy as np
import mujoco

def randomize(m, d, rng):
    """
    Randomize a few physical properties each reset.
    - mass of 'pole' body
    - global dof damping
    - gravity z
    """
    body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pole")
    mass_scale = rng.uniform(0.9, 1.1)
    m.body_mass[body] *= mass_scale

    damping_scale = rng.uniform(0.9, 1.1)
    m.dof_damping[:] *= damping_scale

    g_scale = rng.uniform(0.95, 1.05)
    m.opt.gravity[2] = -9.81 * g_scale

    # Return what changed for logging
    return dict(mass_scale=float(mass_scale),
                damping_scale=float(damping_scale),
                gravity=float(m.opt.gravity[2]))