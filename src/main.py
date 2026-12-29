import argparse

import method_solver
import noise
import plot
from params import Parameters


def parse_args(argv=None):
    d = Parameters  # class attributes hold the defaults
    p = argparse.ArgumentParser(description="Damped driven harmonic oscillator with Gaussian white noise",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--x0", type=float, default=d.x0, help="initial position")
    p.add_argument("--v0", type=float, default=d.v0, help="initial velocity")
    p.add_argument("--omega", type=float, default=d.omega, help="natural angular frequency")
    p.add_argument("--gamma", type=float, default=d.gamma, help="damping coefficient")
    p.add_argument("--force", type=float, default=d.F0_M, help="driving amplitude F0/m")
    p.add_argument("--omega-force", type=float, default=d.omegaforce, help="driving angular frequency")
    p.add_argument("--sigma", type=float, default=d.sigma, help="noise strength")
    p.add_argument("--seed", type=int, default=d.seed, help="noise seed")
    p.add_argument("--dt", type=float, help="time step (1/(100 omega) if not given)")
    p.add_argument("--tfinal", type=float, help="end time (100/gamma if not given)")
    p.add_argument("--save", metavar="FILE", help="save the plot to FILE instead of showing it")
    a = p.parse_args(argv)
    try:
        params = Parameters(x0=a.x0, v0=a.v0, omega=a.omega, omegaforce=a.omega_force, gamma=a.gamma,
                            F0_M=a.force, sigma=a.sigma, seed=a.seed, dt=a.dt, tfinal=a.tfinal)
    except ValueError as e:
        p.error(str(e))
    return params, a.save


def main(argv=None):
    params, save = parse_args(argv)
    eta = noise.gen_noise(params)
    sol_euler = method_solver.Euler_Method(params, eta)
    # RK45 is only meaningful without noise
    sol_rk45 = method_solver.RK45_Method(params) if params.sigma == 0 else None
    print("Euler Method Eval Count:", sol_euler[2])
    if sol_rk45 is not None:
        print("RK45 Method Eval Count:", sol_rk45[2])
    plot.plot_x(params, sol_euler, sol_rk45, save)


if __name__ == "__main__":
    main()
