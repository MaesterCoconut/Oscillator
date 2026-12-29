import numpy as np
import pytest

from analytic import exact_solution, stationary_variance
from main import main
from method_solver import Euler_Method, RK45_Method
from noise import gen_noise
from params import Parameters


def quiet(**kw):
    return Parameters(**{"x0": 1.0, "v0": -0.5, "omega": 2.0, "omegaforce": 1.3, "gamma": 0.3,
                         "F0_M": 0.7, "sigma": 0.0, "tfinal": 10.0, **kw})


@pytest.mark.parametrize("gamma", [0.0, 0.3, 2.0, 5.0])  # undamped, under, critical, over
def test_rk45_matches_exact_solution(gamma):
    p = quiet(gamma=gamma)
    x, _, _ = RK45_Method(p, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(x, exact_solution(p, p.Tseries), atol=1e-7)


def test_euler_is_first_order():
    errors = []
    for dt in (0.004, 0.002, 0.001):
        p = quiet(dt=dt)
        x, _, _ = Euler_Method(p, gen_noise(p))
        errors.append(np.abs(x - exact_solution(p, p.Tseries)).max())
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    np.testing.assert_allclose(orders, 1, atol=0.05)


def test_seed_controls_noise():
    a, b, c = (gen_noise(quiet(seed=s)) for s in (1, 1, 2))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("dt", [0.01, 0.005])
def test_noise_gives_theoretical_variance_at_any_dt(dt):
    # Sampling error is about 1 / sqrt(gamma T) = 3%; Euler adds a bias of up to 4%
    p = Parameters(x0=0, v0=0, omega=2.0, gamma=0.5, F0_M=0, sigma=0.8, seed=3, dt=dt, tfinal=2000)
    x, _, _ = Euler_Method(p, gen_noise(p))
    assert x[p.N // 100:].var() == pytest.approx(stationary_variance(p), rel=0.15)


@pytest.mark.parametrize("sigma", ["0", "0.55"])
def test_command_line_saves_plot(tmp_path, sigma):
    out = tmp_path / "x.png"
    main(["--tfinal", "1", "--sigma", sigma, "--save", str(out)])
    assert out.stat().st_size > 0


def test_rk45_refuses_noise():
    with pytest.raises(ValueError):
        RK45_Method(quiet(sigma=0.1))


def test_bad_parameters_are_rejected():
    with pytest.raises(ValueError):
        Parameters(gamma=0)
    with pytest.raises(ValueError):
        Parameters(omega=0)
