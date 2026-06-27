import params
import oscillator
import method_solver
import noise
import numpy as np

inputx0 = input("Choose intial position: ")
inputv0 = input("Choose intial velocity: ")
inputomega = input("Choose angular frequency: ")
inputgamma = input("Choose dampning coefficient: ")
inputforce = input("Choose driving force coefficient: ")
inputnoise = input("Choose noise coefficient: ")
inputseed = input("Choose noise seed: ")

params = params.Parameters(float(inputx0), float(inputv0), float(inputomega),
                           float(inputgamma), float(inputforce), float(inputnoise), int(inputseed))

dt = 1/params.omega / 100
tfinal = 1/params.gamma * 100
N = int(tfinal / dt)
Tseries = np.linspace(0, tfinal, num=N)

global noise
noise = noise.gen_noise(N)

sol_euler = method_solver.Euler_Method(params, N, dt, Tseries)
sol_rk45 = method_solver.RK45_Method(params, Tseries, tfinal)

