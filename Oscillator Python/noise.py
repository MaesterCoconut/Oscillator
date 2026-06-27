import params
import numpy as np

def gen_noise(params):
    eta = np.random.randn(params.N)
    return eta