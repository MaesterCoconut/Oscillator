from dataclasses import dataclass, field

import numpy as np


@dataclass
class Parameters:
    """Physical parameters and time grid. Defaults follow docs/Oscillator.pdf.

    The grid has N steps of exactly dt, so Tseries holds N + 1 times.
    If not given, dt = 1 / (100 omega) and tfinal = 100 / gamma.
    """
    x0: float = 1.0
    v0: float = 0.0
    omega: float = 5.2 * np.pi
    omegaforce: float = 1.2 * np.pi
    gamma: float = 0.75
    F0_M: float = 1.0
    sigma: float = 0.55
    seed: int = 0
    dt: float | None = None
    tfinal: float | None = None
    N: int = field(init=False)
    Tseries: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if self.omega <= 0:
            raise ValueError("omega must be positive")
        if self.gamma < 0 or self.sigma < 0:
            raise ValueError("gamma and sigma must not be negative")
        if self.dt is None:
            self.dt = 1 / self.omega / 100
        if self.tfinal is None:
            if self.gamma == 0:
                raise ValueError("tfinal is required when gamma is 0")
            self.tfinal = 100 / self.gamma
        if self.dt <= 0 or self.tfinal < self.dt:
            raise ValueError("need 0 < dt <= tfinal")
        self.N = round(self.tfinal / self.dt)
        self.Tseries = np.arange(self.N + 1) * self.dt
        self.tfinal = float(self.Tseries[-1])
