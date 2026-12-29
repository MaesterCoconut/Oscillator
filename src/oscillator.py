import numpy as np


def oscillatorfunc(t, state, params, eta=0.0):
    """Right-hand side (dx/dt, dv/dt), where eta is the noise value at time t."""
    x, v = state
    dv = (
        -2 * params.gamma * v - params.omega ** 2 * x
        + params.F0_M * np.cos(params.omegaforce * t) + params.sigma * eta
    )
    return v, dv
