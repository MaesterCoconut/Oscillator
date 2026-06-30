import numpy as np

def oscillatorfunc(t, state, params, noise):
    x, v = state
    dx = v
    dv = (
        -2 * params.gamma * v - params.omega ** 2 * x + params.F0_M * np.cos(params.omegaforce * t)
        + params.sigma * noise[int(t / params.dt) - 1]
    )

    return np.array([dx, dv])
