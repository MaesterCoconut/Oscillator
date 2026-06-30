from dataclasses import dataclass
import numpy as np


@dataclass
class Parameters:
    x0: float
    v0: float
    omega: float
    omegaforce: float
    gamma: float
    F0_M: float
    sigma: float
    seed: int
    dt = 0
    tfinal = 0
    N = 0
    Tseries = np.array(0)
