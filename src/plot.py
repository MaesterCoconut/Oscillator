import matplotlib.pyplot as plt


def plot_x(params, sol_euler, sol_rk45, save=None):
    plt.plot(params.Tseries, sol_euler[0], label='Euler')
    if sol_rk45 is not None:
        plt.plot(params.Tseries, sol_rk45[0], label='RK45')
    plt.title("x as a Function of t")
    plt.xlabel('t')
    plt.ylabel('x')
    plt.legend()
    if save:
        plt.savefig(save, dpi=200)
    else:
        plt.show()
