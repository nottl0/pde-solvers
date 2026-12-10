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

# Because omega is periodic for Taylor - Green, at the endpoints (because there is no i-1 at 0 and i+1 at n)
# [[-2 1 0 0 0 ... 1](<- the 1 just rolls over because its really a neighbor to 0th position),
# [1 -2 1 0 ... 0 0][0 1 -2 1 0 ... 0] ,..., [1 ... 0 1 -2 0] (the 1 just rolls over ->)[1 ... 0 1 -2]]
# L is tridiagonal summetrix matrix (wow!) so the difference is valid in both dimensions
def laplacian_1d_periodic(n, dx):
    return (sparse.eye(n, k=-1) + sparse.eye(n, k=1) - 2*sparse.eye(n)
            + sparse.eye(n, k=n-1) + sparse.eye(n, k=-(n-1))) / dx**2

# -2 1 0 0 1 
# 1 -2 1 0 0 
# 0 1 -2 1 0 
# 0 0 1 -2 1
# 1 0 0 1 -2

# d²/dy² along axis 0, d²/dx² along axis 1
def laplacian_2d(omega, L):
    return L @ omega + (L @ omega.T).T

# w_t + \textbf{u} \cdot \nabla w = \nu \nabla^2 w
# w_t = - [u, v]^T \cdot [dw/dx, dw/dy]^T + \nu [d^2w/dx^2, d^2w/dy^2]^T
# Here u,v and w are [n, n] in shape
def solver(omega, dx, dt, nt, nx, nu):
    # laplacian matrix
    L = laplacian_1d_periodic(nx, dx)
    for _ in range(nt):
        psi = fft(omega, dx)
        u = partial(psi, dx, "y")
        v = -partial(psi, dx, "x")

        omega_t = - (u * partial(omega, dx, "x") + v * partial(omega, dx, "y")) + \
                nu * laplacian_2d(omega, L) 
        omega += dt * omega_t
    return omega

def main():
    nx = 200
    T = 1
    nu = 0.1

    # Stop at nx - 1 not nx because its periodic and the function u is the same at 0 and 2pi (wrap around)
    x = np.linspace(0, 2*jnp.pi, nx, endpoint=False)
    y = np.linspace(0, 2*jnp.pi, nx, endpoint=False)

    dx = 2*jnp.pi / nx
    dt = 0.0001

    # coordinate grid
    # arrays have shape (ny, nx), with u[j, i] at (x[i], y[j])
    X, Y = np.meshgrid(x, y)

    times = [0.0, 0.25, 0.5, T]
    fig, axs = plt.subplots(2, len(times), figsize=(16, 8.5),
                            sharex=True, sharey=True)
    norm = Normalize(vmin=0, vmax=1)  # max speed at t=0 is 1

    # initial condition
    u_init, v_init = exact_u(X, Y, 0, nu)
    omega_init = partial(v_init, dx, "x") - partial(u_init, dx, "y")
            

    for col, t0 in enumerate(times):
        
        u, v = exact_u(X, Y, t0, nu)
        u, v = np.asarray(u), np.asarray(v)
        speed = np.sqrt(u**2 + v**2)

        # for each t0 adjust the number of nt steps
        if t0 == 0:
            omega = omega_init
        else:
            nt = int(round(t0 / dt))
            dt = t0 / nt 
            omega = solver(omega_init, dx, dt, nt, nx, nu)
        psi = fft(omega, dx)
        u_estimated = partial(psi, dx, "y")
        v_estimated = -partial(psi, dx, "x")
        speed_estimated = np.sqrt(u_estimated**2 + v_estimated**2)

        print(f"t={t0}: max|speed_num - speed_ex| = {np.abs(speed_estimated - speed).max():.2e}")

        for row, (u, v, label) in enumerate([(u, v, "analytical"),
                                             (u_estimated, v_estimated, "numerical")]):
            ax = axs[row, col]
            speed = np.sqrt(u**2 + v**2)
            im = ax.pcolormesh(X, Y, speed, cmap="viridis", norm=norm, shading="auto")
            ax.streamplot(x, y, u, v, color="b")
            ax.set_title(f"{label}, t = {t0}")
            ax.set_aspect("equal")

    fig.colorbar(im, ax=axs, label="speed")
    fig.savefig("../assets/2D/Taylor-Green_flow_solver.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    main()