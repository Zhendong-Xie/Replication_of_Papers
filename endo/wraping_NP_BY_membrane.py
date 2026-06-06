"""Wrapping of nanoparticles by membranes"""

import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Data
# -----------------------------
u = np.linspace(0, 5, 500)

# rho = 0: discontinuous wrapping at u = 2
x_rho0 = np.where(u < 2, 0, 1)

# finite rho: use sigmoid functions to mimic smooth wrapping
def smooth_wrapping(u, u0=2.0, width=0.25):
    return 1 / (1 + np.exp(-(u - u0) / width))

x_small_rho = smooth_wrapping(u, u0=2.0, width=0.22)
x_large_rho = smooth_wrapping(u, u0=2.0, width=0.70)

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(7, 5))

plt.plot(u, x_rho0, color='black', linewidth=2.5, label=r'$\rho=0$')
plt.plot(u, x_small_rho, linewidth=2.5, label=r'small $\rho$')
plt.plot(u, x_large_rho, linewidth=2.5, label=r'larger $\rho$')

plt.xlabel(r'rescaled adhesion energy $u$', fontsize=14)
plt.ylabel(r'wrapping fraction $x$', fontsize=14)
plt.title(r'finite $\rho$ smooths wrapping', fontsize=16)

plt.xlim(0, 5)
plt.ylim(-0.05, 1.05)

plt.legend(frameon=True, fontsize=12)
plt.tight_layout()
plt.show()