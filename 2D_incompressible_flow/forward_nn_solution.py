import jax
import jax.numpy as jnp
from jax.experimental import sparse
import matplotlib.pyplot as plt
import functools as ft
import itertools as it
import hydra
from omegaconf import DictConfig as Config
import optax
import time
from pathlib import Path
from matplotlib.colors import Normalize
import numpy as np

TWO_PI = 2 * jnp.pi
########## DATASET ##########

# The exact solution for flow u(u(x, y, t), v(x, y, t)) 
# when k = 1 and U_0 = 1
def exact_u(x, y, t, nu):     
    # velocity decay
    F = jnp.exp(-2*nu*t)
    u = jnp.sin(x) * jnp.cos(y) * F
    v = - jnp.cos(x) * jnp.sin(y) * F
    return jnp.stack([u, v])

def get_dataset(key, config):
    n = config.batch_size
    while True:
        yield {
            # collocation points for the PDE residual, in [0, 2pi]^2 x [0, t_max]
            "x_f": jax.random.uniform(next(key), (n, 2), maxval=TWO_PI),
            "t_f": jax.random.uniform(next(key), (n,), maxval=config.t_max),
            # points at t = 0 for the initial condition
            "x_ic": jax.random.uniform(next(key), (n, 2), maxval=TWO_PI),
            # coordinate along an edge, used for the periodic BC (x=0 vs 2pi, y=0 vs 2pi)
            "x_b": jax.random.uniform(next(key), (n,), maxval=TWO_PI),
            "t_b": jax.random.uniform(next(key), (n,), maxval=config.t_max),
        }
########### MODEL ###########

# Model parsameter initialization
def init_param_state(key, config: Config) -> list:
    zero_init = jax.nn.initializers.zeros
    glorot_init = jax.nn.initializers.glorot_normal()
    dtype = jnp.dtype(config.dtype)

    params = []
    for fan_in, fan_out in zip(config.layer_nodes[:-1], config.layer_nodes[1:]):
        params.append({
            # using xe initialization with tanh activation
            "w": glorot_init(next(key), (fan_in, fan_out), dtype),
            "b": zero_init(next(key), (fan_out,), dtype),
        })
    return params

# psi_net function that returns the result of one pass through the model ((x, y, t) -> psi streamfunction)
# to make later grad computation in physics loss (residual) easier
# grad requires the output of a function to be a scalar, vmap will be used for batching loss computation
def psi_net(params, pos, t):
    x, y = pos
    h = jnp.stack([x, y, t])
    for layer in params[:-1]:
        h = jnp.tanh(h @ layer["w"] + layer["b"])
    return (h @ params[-1]["w"] + params[-1]["b"])[0]

##### TRAINING #####

# A class that will store the results of the previouysly computed 
# metrics to show them when called instead of the current ones
class RecordWriter:
    prev = None

    def __call__(self, metrics, every=1):
        prev, self.prev = self.prev, metrics
        # print only every few number of steps
        if prev is not None and prev["step"] % every == 0:
            print(*(f"{k}: {float(v):.4g}" for k, v in prev.items()), sep="\t")

    # Flush the last measurement even it the step is not increment of every
    def flush(self):
        if self.prev is not None:
            print(*(f"{k}: {float(v):.4g}" for k, v in self.prev.items()), sep="\t")

import jax, jax.numpy as jnp

def vel(params, pos, t):
    psi_x, psi_y = jax.grad(psi_net, 1)(params, pos, t)
    return jnp.stack([psi_y, -psi_x])

# omega = v_x - u_y = -laplacian(psi)
def omega(params, pos, t):
    H = jax.hessian(psi_net, 1)(params, pos, t)
    return -(H[0, 0] + H[1, 1])

# The loss ensuring that the model minimizes the difference between left and right
# sides of the continuity equation (rewritten using vorticity w)
def residual(params, pos, t, nu):
    w_t = jax.grad(omega, 2)(params, pos, t)
    w_x, w_y = jax.grad(omega, 1)(params, pos, t)
    H = jax.hessian(omega, 1)(params, pos, t)
    u, v = vel(params, pos, t)
    return w_t + u * w_x + v * w_y - nu * (H[0, 0] + H[1, 1])

def loss_fn(params, batch, nu, w):
    L = 2 * jnp.pi
    r = jax.vmap(residual, (None, 0, 0, None))(params, batch["x_f"], batch["t_f"], nu)

    u_ic = jax.vmap(vel, (None, 0, None))(params, batch["x_ic"], 0.0)
    x0, y0 = batch["x_ic"][:, 0], batch["x_ic"][:, 1]
    u0 = jnp.sin(x0) * jnp.cos(y0)
    v0 = -jnp.cos(x0) * jnp.sin(y0)

    def edge_diff(pa, pb):
        t = batch["t_b"]
        va, vb = (jax.vmap(vel, (None, 0, 0))(params, p, t) for p in (pa, pb))
        wa, wb = (jax.vmap(omega, (None, 0, 0))(params, p, t) for p in (pa, pb))
        return jnp.mean((va - vb)**2) + jnp.mean((wa - wb)**2)

    s = batch["x_b"]; z = jnp.zeros_like(s)
    l_bc = (edge_diff(jnp.stack([z, s], -1), jnp.stack([z + L, s], -1))    # x = 0 vs 2π
          + edge_diff(jnp.stack([s, z], -1), jnp.stack([s, z + L], -1)))   # y = 0 vs 2π

    l_pde = jnp.mean(r**2)
    l_ic  = jnp.mean((u_ic[:, 0] - u0)**2 + (u_ic[:, 1] - v0)**2)
    total = w["pde"] * l_pde + w["ic"] * l_ic + w["bc"] * l_bc
    return total, {"pde": l_pde, "ic": l_ic, "bc": l_bc}

# Wrap training step outside jax jit, bcs config of type DictConfig cant be traced by jit
def make_train_step(config):
    opt = optax.adam(config.learning_rate)
    w = {"pde": config.w_pde, "ic": config.w_ic, "bc": config.w_bc}

    @jax.jit
    def train_step(params, opt_state, batch):
        (loss, parts), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch, config.nu, w)
        updates, opt_state = opt.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, {"loss": loss, **parts}
    return opt, train_step

def train_loop(config):
    # Initialize a random key from config seed
    root = jax.random.key(config.seed)
    # Separate the data and param_init keys
    init_root, data_root = jax.random.split(root)
    # Create a generator that takes in the root key infinite sequence of integers it.count() 
    # It raps around jax.random_fold_in which derives a random key form the root_key and i
    # key is now a generator that returns a random key on each next(key)
    init_key = map(ft.partial(jax.random.fold_in, init_root), it.count())
    data_key = map(ft.partial(jax.random.fold_in, data_root), it.count())

    params = init_param_state(init_key, config)
    opt, train_step = make_train_step(config)
    opt_state = opt.init(params)
    batches = get_dataset(data_key, config)

    rw = RecordWriter()
    for step in range(config.num_train_steps):
        params, opt_state, metrics = train_step(params, opt_state, next(batches))
        if step % 500 == 0:
            rw({"step": step} | metrics, every=500)
    return params

# Decorator that loads the config
@hydra.main(version_base=None, config_path="../configs", config_name="config2D")
def main(config):
    params = train_loop(config)

    nx = 200
    T = 1
    nu = config.nu

    # endpoint=False: the domain is periodic, so 2pi is the same point as 0
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    y = np.linspace(0, 2 * np.pi, nx, endpoint=False)

    # arrays have shape (ny, nx), with u[j, i] at (x[i], y[j])
    X, Y = np.meshgrid(x, y)
    pos = jnp.stack([X.ravel(), Y.ravel()], -1)        # (nx*ny, 2)

    vel_grid = jax.jit(jax.vmap(vel, (None, 0, None)))

    times = [0.0, 0.25, 0.5, T]                         # config.t_max should be >= T
    fig, axs = plt.subplots(2, len(times), figsize=(16, 8.5),
                            sharex=True, sharey=True)
    norm = Normalize(vmin=0, vmax=1)                    # max speed at t=0 is 1

    for col, t0 in enumerate(times):
        # analytical solution
        u, v = np.asarray(exact_u(X, Y, t0, nu))
        speed = np.sqrt(u**2 + v**2)

        # NN solution: (nx*ny, 2) -> (2, ny, nx)
        u_nn, v_nn = np.asarray(vel_grid(params, pos, t0)).T.reshape(2, nx, nx)
        speed_nn = np.sqrt(u_nn**2 + v_nn**2)

        print(f"t={t0}: max|speed_nn - speed_ex| = {np.abs(speed_nn - speed).max():.2e}")

        for row, (uu, vv, label) in enumerate([(u, v, "analytical"),
                                               (u_nn, v_nn, "NN")]):
            ax = axs[row, col]
            sp = np.sqrt(uu**2 + vv**2)
            im = ax.pcolormesh(X, Y, sp, cmap="viridis", norm=norm, shading="auto")
            ax.streamplot(x, y, uu, vv, color="b")
            ax.set_title(f"{label}, t = {t0}")
            ax.set_aspect("equal")

    fig.colorbar(im, ax=axs, label="speed")

    out = Path(__file__).resolve().parent.parent / "assets" / "2D" / "Taylor-Green_flow_solver_nn.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()