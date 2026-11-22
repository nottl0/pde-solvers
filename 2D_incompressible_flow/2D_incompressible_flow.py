import jax.numpy as jnp
from jax.experimental import sparse
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

# For now using np since streamplot uses masked numpy arrays incompatible w jax
# import jax
# # Set precision to float64 for correct grid spacing 
# # Matplotlib rules for equal spacing are stricter than 
# # jaxs default float32 precision allows
# jax.config.update("jax_enable_x64", True)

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

def main():
    nx = 200
    T = 1
    nu = 0.1

    
    x = np.linspace(0, 2*jnp.pi, nx + 1)
    y = np.linspace(0, 2*jnp.pi, nx + 1)
    # coordinate grid
    X, Y = np.meshgrid(x, y)

    fig, axs = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)
    norm = Normalize(vmin=0, vmax=1)  # max speed at t=0 is 1

    for ax, t0 in zip(axs.flat, (0.0, 0.25, 0.5, T)):
        u, v = exact_u(X, Y, t0, nu)
        u, v = np.asarray(u), np.asarray(v)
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