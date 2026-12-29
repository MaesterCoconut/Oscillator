import numpy as np


def exact_solution(params, t):
    """Exact x(t) of the noise-free (sigma = 0) driven oscillator, any damping."""
    g, w, W = params.gamma, params.omega, params.omegaforce
    denom = w ** 2 - W ** 2 + 2j * g * W
    if denom == 0:
        raise ValueError("no steady state: undamped oscillator driven at resonance")
    amp = params.F0_M / denom  # steady state is Re(amp * exp(i W t))

    # The transient carries whatever the steady state misses at t = 0
    a = params.x0 - amp.real
    b = params.v0 - (1j * W * amp).real
    k = np.sqrt(complex(g ** 2 - w ** 2))
    if k == 0:
        c, s = np.exp(-g * t), t * np.exp(-g * t)
    else:
        up, down = np.exp((k - g) * t), np.exp(-(k + g) * t)
        c, s = (up + down) / 2, (up - down) / (2 * k)
    return (a * c + (b + g * a) * s + amp * np.exp(1j * W * t)).real


def stationary_variance(params):
    """Long-time variance of x about its mean, for white noise of strength sigma."""
    return params.sigma ** 2 / (4 * params.gamma * params.omega ** 2)
