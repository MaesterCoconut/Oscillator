import scipy.integrate as integ
import oscillator
import params
import numpy as np
from main import noise


def Euler_Method(params, N, dt, Tseries):
    x_list = [params.x0]
    v_list = [params.v0]
    count = 0
    for n in range(1, N):
        x_curr = x_list[-1]
        v_curr = v_list[-1]
        x_list.append(x_curr + dt * oscillator.oscillatorfunc(Tseries[n], x_curr, v_curr, noise)[0])
        v_list.append(v_curr + dt * oscillator.oscillatorfunc(Tseries[n], x_curr, v_curr, noise)[1])
        count += 1
    return x_list, v_list, count

def wrapper(t, y):
    x, v = y
    return oscillator.oscillatorfunc(t, x, v)

def RK45_Method(params, Tseries, tfinal):
    sol = integ.solve_ivp(wrapper, (0, tfinal), (params.x0, params.v0), t_eval=Tseries, method="RK45")
    return sol.t, sol.y[0]
