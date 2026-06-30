import params
import oscillator
import noise
import plot
import stat_analysis
import numpy as np
import scipy.integrate as integ

inputx0 = input("Choose initial position: ")
inputv0 = input("Choose initial velocity: ")
inputomega = input("Choose angular frequency: ")
inputgamma = input("Choose damping coefficient: ")
inputforce = input("Choose driving force coefficient: ")
inputomegaforce = input("Choose driving force angular frequency: ")
inputnoise = input("Choose noise coefficient: ")
inputseed = input("Choose noise seed: ")

params = params.Parameters(float(inputx0), float(inputv0), float(inputomega), float(inputomegaforce),
                           float(inputgamma), float(inputforce), float(inputnoise), int(inputseed))

params.dt = 1/params.omega / 100
params.tfinal = 1/params.gamma * 100
params.N = int(params.tfinal / params.dt)
params.Tseries = np.linspace(0, params.tfinal, num=params.N)

noise = noise.gen_noise(params)

def Euler_Method(params):
    x_list = [params.x0]
    v_list = [params.v0]
    count = 0
    for n in range(1, params.N):
        x_curr = x_list[-1]
        v_curr = v_list[-1]
        x_list.append(x_curr + params.dt * oscillator.oscillatorfunc(params.Tseries[n],
                                                                     (x_curr, v_curr), params, noise)[0])
        v_list.append(v_curr + params.dt * oscillator.oscillatorfunc(params.Tseries[n],
                                                                     (x_curr, v_curr), params, noise)[1])
        count += 1
    return x_list, v_list, count

def wrapper(t, y):
    x, v = y
    return oscillator.oscillatorfunc(t, (x, v), params, noise)

def RK45_Method(params):
    sol = integ.solve_ivp(wrapper, (0, params.tfinal), (params.x0, params.v0), t_eval=params.Tseries
                          , method="RK45")
    return sol.t, sol.y[0], sol.nfev

sol_euler = Euler_Method(params)
sol_rk45 = RK45_Method(params)

plot.plot_x(params, sol_euler, sol_rk45)
#stat_analysis.analysis(params, sol_euler, sol_rk45)
