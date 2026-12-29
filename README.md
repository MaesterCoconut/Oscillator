# Oscillator
Numerical Simulation of a Damped Driven Harmonic Oscillator

## Overview

This project simulates a damped driven harmonic oscillator under Gaussian white noise:

$$\ddot{x} + 2\gamma\dot{x} + \omega_0^2 x = \frac{F_0}{m}\cos(\Omega t) + \sigma\eta(t), \qquad \langle\eta(t)\eta(t')\rangle = \delta(t-t')$$

## Usage

```
pip install -r requirements.txt
python src/main.py                         # parameters from docs/Oscillator.pdf
python src/main.py --sigma 0 --tfinal 10   # no noise, shorter run
python src/main.py --help                  # all options
python -m pytest                           # tests
```

## Features

- Euler solver (Euler-Maruyama when noise is on)
- RK45 solver (SciPy), used as the reference when there is no noise
- Reproducible Gaussian white noise, scaled so results do not depend on the time step
- Function evaluation count comparison (noise-free runs)
- Tests against the exact noise-free solution and the theoretical noise variance

## Future Work

- Power Spectral Density
- FFT Analysis
