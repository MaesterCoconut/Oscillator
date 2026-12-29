import numpy as np


def gen_noise(params):
    """Discretised Gaussian white noise, one value per time step.

    White noise has <eta(t) eta(t')> = delta(t - t'). Its average over a step
    of length dt has variance 1 / dt, hence the 1 / sqrt(dt) factor. Without
    it the effect of the noise would vanish as dt -> 0.
    """
    rng = np.random.default_rng(params.seed)
    return rng.standard_normal(params.N) / np.sqrt(params.dt)
