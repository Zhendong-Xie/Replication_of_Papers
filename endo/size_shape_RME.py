"""Size and shape effects on receptor-mediated endocytosis of nanoparticles"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import lambertw

# -----------------------------
# Parameters from the paper
# -----------------------------
kappa = 20.0          # bending modulus, in kBT
A0 = 15 * 15         # receptor cross-sectional area, nm^2
n0 = 0.05            # initial receptor density
mu = 20.0            # ligand-receptor binding energy, in kBT

# -----------------------------
# Core functions
# -----------------------------

def bending_energy_density(R, alpha):
    """
    Eq. (3)
    EBend / S = A0*kappa*(8+alpha) / [2*R^2*(2+alpha)]
    
    R: nanoparticle radius, nm
    alpha: aspect ratio L/R
    """
    return A0 * kappa * (8 + alpha) / (2 * R**2 * (2 + alpha))


def nb_star(R, alpha):
    """
    Eq. (6), bound receptor density.
    """
    E = bending_energy_density(R, alpha)
    return (1 - np.exp(-E)) / (1 - np.exp(-mu))


def nf_star(R, alpha):
    """
    Eq. (6), free receptor density.
    """
    E = bending_energy_density(R, alpha)
    return (np.exp(E) - 1) / (np.exp(mu) - 1)


def particle_area(R, alpha):
    """
    Surface area of rod-like NP:
    S = 2*pi*R^2*(2+alpha) / A0
    
    Here S is measured in receptor-area units.
    """
    return 2 * np.pi * R**2 * (2 + alpha) / A0


def diffusion_length(R, alpha):
    """
    Eq. (8)
    l_diff = sqrt[ S(nb* - n0) / (pi(n0 - nf*)) ]
    
    Invalid regions are assigned NaN.
    """
    nb = nb_star(R, alpha)
    nf = nf_star(R, alpha)
    S = particle_area(R, alpha)

    numerator = S * (nb - n0)
    denominator = np.pi * (n0 - nf)

    ldiff = np.full_like(np.asarray(R, dtype=float), np.nan, dtype=float)

    valid = (numerator > 0) & (denominator > 0)
    ldiff[valid] = np.sqrt(numerator[valid] / denominator[valid])

    return ldiff


def R_min(alpha):
    """
    Eq. (7)
    """
    return np.sqrt(
        A0 * kappa * (8 + alpha)
        / (2 * (2 + alpha) * (mu + np.log(n0)))
    )


def R_opt(alpha):
    """
    Eq. (9)
    """
    W = np.real(lambertw(n0 * np.exp(mu + 1)))
    return np.sqrt(
        kappa * A0 * (8 + alpha)
        / (2 * (2 + alpha) * (W - 1))
    )


# -----------------------------
# Fig. 2: phase diagram
# -----------------------------

R_values = np.linspace(10, 38, 300)
alpha_values = np.linspace(0, 20, 300)

A, R = np.meshgrid(alpha_values, R_values)

ldiff = diffusion_length(R, A)
speed = 1 / ldiff

fig, ax = plt.subplots(figsize=(7, 6))

pcm = ax.pcolormesh(
    A,
    R,
    speed,
    shading='auto',
    cmap='turbo'
)

cb = plt.colorbar(pcm, ax=ax)
cb.set_label(r'$1/l_{\mathrm{diff}}$', fontsize=13)

alpha_line = np.linspace(0, 20, 400)

ax.plot(
    alpha_line,
    R_opt(alpha_line),
    color='white',
    linewidth=2.5,
    label=r'$R_{\mathrm{opt}}$'
)

ax.plot(
    alpha_line,
    R_min(alpha_line),
    color='white',
    linewidth=2.0,
    linestyle='--',
    label=r'$R_{\min}$'
)

ax.set_xlabel(r'Aspect ratio $\alpha=L/R$', fontsize=13)
ax.set_ylabel(r'Radius $R$ (nm)', fontsize=13)
ax.set_title('Endocytosis phase diagram', fontsize=15)

ax.set_xlim(0, 20)
ax.set_ylim(10, 38)
ax.legend(frameon=False)

plt.tight_layout()
plt.show()


# -----------------------------
# Fig. 3(a): ldiff vs R at fixed alpha
# -----------------------------

R_plot = np.linspace(10, 50, 500)
alpha_list = [0, 5, 10, 15]

fig, ax = plt.subplots(figsize=(6, 5))

for alpha in alpha_list:
    l = diffusion_length(R_plot, alpha)
    ax.plot(R_plot, l, linewidth=2, label=fr'$\alpha={alpha}$')

ax.set_xlabel(r'Radius $R$ (nm)', fontsize=13)
ax.set_ylabel(r'$l_{\mathrm{diff}}$', fontsize=13)
ax.set_title(r'$l_{\mathrm{diff}}$ as a function of $R$', fontsize=14)
ax.set_ylim(0, 80)
ax.legend(frameon=False)

plt.tight_layout()
plt.show()


# -----------------------------
# Fig. 3(b): ldiff vs alpha at fixed R
# -----------------------------

alpha_plot = np.linspace(0, 20, 500)
R_list = [15, 20, 25, 30]

fig, ax = plt.subplots(figsize=(6, 5))

for R0 in R_list:
    l = diffusion_length(R0 * np.ones_like(alpha_plot), alpha_plot)
    ax.plot(alpha_plot, l, linewidth=2, label=fr'$R={R0}$ nm')

ax.set_xlabel(r'Aspect ratio $\alpha=L/R$', fontsize=13)
ax.set_ylabel(r'$l_{\mathrm{diff}}$', fontsize=13)
ax.set_title(r'$l_{\mathrm{diff}}$ as a function of $\alpha$', fontsize=14)
ax.set_ylim(0, 80)
ax.legend(frameon=False)

plt.tight_layout()
plt.show()


# -----------------------------
# Print key values
# -----------------------------

print("R_min for sphere alpha=0:", R_min(0), "nm")
print("R_opt for sphere alpha=0:", R_opt(0), "nm")