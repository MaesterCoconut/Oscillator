from dataclasses import dataclass
import numpy as np


@dataclass
class Parameters:
    x0 = float
    v0 = float
    w0 = float
    gamma = float
    omega = float
    sigma = float
    F0_M = float
    seed = int
    dt = 1/omega / 100
    tfinal = 1/gamma * 100
    N = int(tfinal / dt)
    Tseries = np.linspace(0, tfinal, num=N)
