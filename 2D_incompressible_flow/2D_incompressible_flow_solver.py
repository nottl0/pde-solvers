import jax.numpy as jnp
from jax.experimental import sparse
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
# For now using np since streamplot uses masked numpy arrays incompatible w jax

# The exact solution for pressure p(x, y, t) when 
# k = 1 (one wavelength over the domain) and U_0 = 1 (max flow speed at t = 0)
def exact_p(x, y, t, nu, rho):
    p = (rho / 4) * (jnp.cos(2 * x) + jnp.cos(2 * y)) * jnp.exp(-4*nu*t)
    return p

# The exact solution for flow u(u(x, y, t), v(x, y, t)) 
# when k = 1 and U_0 = 1
def exact_u(x, y, t, nu):
    # velocity decay
    F = jnp.exp(-2*nu*t)
    u = jnp.sin(x) * jnp.cos(y) * F
    v = - jnp.cos(x) * jnp.sin(y) * F
    return jnp.stack([u, v])

################### Numerical Solution #########################

# Function that uses FFT to obtain \psi from \omega using 
# \nabla^2 \psi = - w
def fft(omega, dx):
    n = omega.shape[0]
    k = 2 * jnp.pi * jnp.fft.fftfreq(n, d=dx)
    KX, KY = jnp.meshgrid(k, k)
    # avoid 0/0
    K2 = (KX**2 + KY**2).at[0, 0].set(1.0)
    psi_hat = (jnp.fft.fft2(omega) / K2).at[0, 0].set(0.0)
    return jnp.fft.ifft2(psi_hat).real

# Estimate partial derivative as a finite difference
# Central space estimation so f_{x+1} = (f_{x+1}-f{x-1})/2*dx
# meshgrid default indexing: axis 1 is x, axis 0 is y
def partial(f, dx, dimension):
    if dimension == "x":
        return (jnp.roll(f, -1, 1) - jnp.roll(f, 1, 1)) / (2 * dx)
    elif dimension == "y":
        return (jnp.roll(f, -1, 0) - jnp.roll(f, 1, 0)) / (2 * dx)
    raise ValueError("Only x or y dimensions are accepted")

# Because omega is periodic, at the endpoints (because there is no i-1 at 0 and i+1 at n)
# [[-2 1 0 0 0 ... 1][1 -2 1 0 ... 0 0][0 1 -2 1 0 ... 0] ,..., [1 ... 0 1 -2 0] [1 ... 0 1 -2]]
# L is tridiagonal summetrix matrix (wow!) so the difference is valid in both dimensions
def laplacian_1d_periodic(n, dx):
    return (sparse.eye(n, k=-1) + sparse.eye(n, k=1) - 2*sparse.eye(n)
            + sparse.eye(n, k=n-1) + sparse.eye(n, k=-(n-1))) / dx**2

# d²/dy² along axis 0, d²/dx² along axis 1
def laplacian_2d(omega, L):
    return L @ omega + (L @ omega.T).T

# w_t + \textbf{u} \cdot \nabla w = \nu \nabla^2 w
# w_t = - [u, v]^T \cdot [dw/dx, dw/dy]^T + \nu [d^2w/dx^2, d^2w/dy^2]^T
# Here u,v and w are [n, n] in shape
def solver(omega, dx, dt, nt, nx, nu):
    # laplacian matrix
    L = laplacian_1d_periodic(nx, dx)
    for _ in nt:
        psi = fft(omega, dx)
        u = partial(psi, "y")
        v = -partial(psi, "x")

        omega_t = - (u * partial(omega, dx, "x") - v * partial(omega, dx, "y")) + \
                nu * laplacian_2d(omega, L) 
        omega += dt * omega_t
    return omega

def main():
    nx = 200
    T = 1
    nu = 0.1

    x = np.linspace(0, 2*jnp.pi, nx + 1)
    y = np.linspace(0, 2*jnp.pi, nx + 1)

    dx = 2*jnp.pi / nx
    dt = 0.0001

    # coordinate grid
    X, Y = np.meshgrid(x, y, indexing='ij')

    fig, axs = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)
    norm = Normalize(vmin=0, vmax=1)  # max speed at t=0 is 1

    for ax, t0 in zip(axs.flat, (0.0, 0.25, 0.5, T)):

        u, v = exact_u(X, Y, t0, nu)
        u, v = np.asarray(u), np.asarray(v)

        # for each t0 adjust the number of nt steps
        nt = int(round(t0 / dt))
        dt = T / nt 

        omega = solver(omega, dx, dt, nt, nx, nu)
        speed = np.sqrt(u**2 + v**2)

        im = ax.pcolormesh(X, Y, speed, cmap="viridis", norm=norm, shading="auto")
        ax.streamplot(X, Y, u, v, color='b')
        ax.set_title(f"t = {t0}")
        ax.set_aspect("equal")

    fig.colorbar(im, ax=axs, label="speed")
    fig.savefig("../assets/2D/Taylor-Green flow.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    plt.show()

if __name__ == "__main__":
    main()