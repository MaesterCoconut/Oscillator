import time

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.axes as ax
import scipy.integrate as integ

'''
Final Project - Itai Ilberg - 215578600
'''
# Initializing my values
w0 = 5.2*np.pi
gamma = 1/3
F0_m = 1
W = 1.2*np.pi
sigma = 0.55
Noise_Seed = 8600
np.random.seed(Noise_Seed)

# Defining dt, T and calculating noise
dt = 0.001
Tfinal = 30
N = int(Tfinal/dt)
Tseries = np.linspace(0, Tfinal, num=N)
eta = np.random.randn(N)

# Plotting noise
plt.plot(eta)
plt.xlabel('Time Step')
plt.ylabel('$\eta$')
plt.title('$\eta$ as a Function of Time')
plt.show()
plt.savefig('outputs/A_noise_time.png')

# Calculating mean and std of noise
mean_eta = np.mean(eta)
std_eta = np.std(eta)
ratio_eta = mean_eta/std_eta
print("Mean:", mean_eta)
print("Standard Deviation:", std_eta)
print("Ratio:", ratio_eta)

# Plotting hist of noise
plt.hist(eta, bins=100)
plt.xlabel('$\eta$')
plt.ylabel('Count')
plt.title('Histogram of $\eta$')
plt.show()
plt.savefig('outputs/A_noise_hist.png')

# Defining my RHS
func = lambda t, x, v: np.array([v, -2/3 * v - (5.2*np.pi)**2 * x + np.cos(1.2*np.pi*t) + 0.55 * eta[int(t/dt) - 1]])

# Defining the function for Euler Method
def Euler_Method(func, x0, v0):
    x_list = [x0]
    v_list = [v0]
    count = 0
    for n in range(1, N):
        x_curr = x_list[-1]
        v_curr = v_list[-1]
        x_list.append(x_curr + dt * func(Tseries[n], x_curr, v_curr)[0])
        v_list.append(v_curr + dt * func(Tseries[n], x_curr, v_curr)[1])
        count += 1
    return x_list, v_list, count

# Calculating runtime of Euler Method
start_time_euler = time.time()
euler = Euler_Method(func, 0, 3)
end_time_euler = time.time()
runtime_euler = end_time_euler - start_time_euler

# Defining a wrapper function for RK45
def wrapper(t, y):
    x, v = y
    return func(t, x, v)

# Calculating runtime of RK45
start_time_RK45 = time.time()
sol = integ.solve_ivp(wrapper, (0, Tfinal), (0, 3), t_eval=Tseries, method="RK45")
end_time_RK45 = time.time()
runtime_rk45 = end_time_RK45 - start_time_RK45

# Plotting both methods
plt.plot(Tseries, euler[0])
plt.plot(sol.t, sol.y[0])
plt.title("x as a Function of t")
plt.xlabel('t')
plt.ylabel('x')
plt.legend(['Euler', 'RK45'])
print("Euler Method Eval Count:", euler[2])
print("RK45 Method Eval Count:", sol.nfev)
print("Euler Method Runtime:", runtime_euler)
print("RK45 Method Runtime:", runtime_rk45)
plt.savefig('outputs/B_time_series_compare.png')
plt.show()

# Keep only the steady state
t_steady = Tseries[20000:]
x_steady = sol.y[0][20000:]

# Calculating fft and psd
xfft = np.fft.fft(x_steady)
Freq = np.fft.fftfreq(len(t_steady), dt)
xpsd = np.abs(xfft) ** 2 / (t_steady * 1/dt)
peakindex = np.argmax(xpsd)
peakfreq = Freq[peakindex]
peakpsd = xpsd[peakindex]
plt.plot(Freq, xpsd)
plt.plot(peakfreq, peakpsd, 'ro')
plt.text(peakfreq, peakpsd, peakfreq)
plt.xlim(-10, 10)
plt.show()