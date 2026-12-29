import numpy as np
import scipy.integrate as integ

import oscillator


def Euler_Method(params, noise):
    """Forward Euler. With white noise this is the Euler-Maruyama scheme."""
    x = np.empty(params.N + 1)
    v = np.empty(params.N + 1)
    x_curr, v_curr = params.x0, params.v0
    x[0], v[0] = x_curr, v_curr
    for n in range(params.N):
        dx, dv = oscillator.oscillatorfunc(params.Tseries[n], (x_curr, v_curr), params, noise[n])
        x_curr += params.dt * dx
        v_curr += params.dt * dv
        x[n + 1], v[n + 1] = x_curr, v_curr
    return x, v, params.N


def RK45_Method(params, rtol=1e-8, atol=1e-10):
    """SciPy's adaptive RK45, the reference solution when there is no noise.

    White noise jumps at every step, which breaks the smoothness that RK45's
    order and error control rely on, so sigma must be 0.
    """
    if params.sigma != 0:
        raise ValueError("RK45 is only valid without noise (sigma = 0)")
    sol = integ.solve_ivp(oscillator.oscillatorfunc, (0, params.tfinal), (params.x0, params.v0),
                          t_eval=params.Tseries, args=(params,), method="RK45", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[0], sol.y[1], sol.nfev
