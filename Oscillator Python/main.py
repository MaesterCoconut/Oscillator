import params
import oscillator
import solver
import noise

params = params.Parameters()

noise = noise.gen_noise(params)

sol_euler = solver.Euler_Method(params)
sol_rk45 = solver.RK45_Method(params)

