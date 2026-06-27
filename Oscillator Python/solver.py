import scipy.integrate as integ
import oscillator
import params
import numpy as np

def Euler_Method(params):
    x_list = [params.x0]
    v_list = [params.v0]
    count = 0
    for n in range(1, params.N):
        x_curr = x_list[-1]
        v_curr = v_list[-1]
        x_list.append(x_curr + params.dt * oscillator.oscillatorfunc(params.Tseries[n], x_curr, v_curr)[0])
        v_list.append(v_curr + params.dt * oscillator.oscillatorfunc(params.Tseries[n], x_curr, v_curr)[1])
        count += 1
    return x_list, v_list, count

def wrapper(t, y):
    x, v = y
    return oscillator.oscillatorfunc(t, x, v)

def RK45(params):
    sol = integ.solve_ivp(wrapper, (0, params.tfinal), (params.x0, params.v0), t_eval=params.Tseries, method="RK45")
    return sol.t, sol.y[0]
