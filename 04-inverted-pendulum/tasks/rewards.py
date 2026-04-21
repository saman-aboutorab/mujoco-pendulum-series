import numpy as np

def upright_reward(theta):
    """1.0 when upright (theta=0), declines with tilt via cos(theta)."""
    return float(np.cos(theta))

def velocity_damping_reward(theta_dot, coeff=0.01):
    """Small penalty on angular speed (encourages stability)."""
    return -coeff * float(theta_dot**2)

def action_penalty(u, coeff=0.001):
    """Small penalty on control effort."""
    return -coeff * float(u**2)

def shaped_reward(theta, theta_dot, u,
                  w_upright=1.0, w_vel=1.0, w_act=1.0):
    """Composable shaping: upright + small damping + small effort penalty."""
    return (
        w_upright * upright_reward(theta)
        + w_vel * velocity_damping_reward(theta_dot)
        + w_act * action_penalty(u)
    )