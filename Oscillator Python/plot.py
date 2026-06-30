import matplotlib.pyplot as plt

def plot_x(params, sol_euler, sol_rk45):
    plt.plot(params.Tseries, sol_euler[0])
    plt.plot(sol_rk45[0], sol_rk45[1])
    plt.title("x as a Function of t")
    plt.xlabel('t')
    plt.ylabel('x')
    plt.legend(['Euler', 'RK45'])
    print("Euler Method Eval Count:", sol_euler[2])
    print("RK45 Method Eval Count:", sol_rk45[2])
    plt.show()