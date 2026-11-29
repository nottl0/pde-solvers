The equations describing 2D (incompressible) fluid flow are characterised by 2 equations: the continuity equation (conservation of mass) and the Navier-Stokes equation (conservation of momentum).

### The continuity equation: 
$$
\begin{aligned}
\nabla \cdot \textbf{u} = 0
\end{aligned}
$$

The equation above conveys that the divergence of the velocity field $\textbf{u}$ is 0, this ensures the flow is incompressible. Whatever flow enters into a consiered region of space has a corresponding outflow. $\textbf{u}$ has 2 components (u(x, y, t), v(x, y, t)), aka the x and y components of the vector. They are defined per position (x, y) at time t.

### The Navier Stokes equation: 
$$
\begin{aligned}
\textbf{u}_t + (\textbf{u} \cdot \nabla) \textbf{u} = -\frac{1}{\rho}\nabla p + v \nabla^2 \textbf{u} + \textbf{f}
\end{aligned}
$$

Here p(x, y, t) is a scalar pressure at a position (x,y) at time t, $\rho$ is a constant density of the fluid, v is kinematic viscosity (dynamic viscosity over density $\frac{\mu}{\rho}$) and $\textbf{f}$ is external body forces (gravity).  

The equation is F = ma for a unit volume of fluid (in 2d: $dV =dxdy$), $\frac{F}{dV} = \rho a \rightarrow a = \frac{F}{\rho dV}$. The acceleration of a fluid parcel (from the field changing in time at its location, plus its being carried into regions of different velocity) equals the net push from pressure differences, plus the net drag from viscous friction with its neighbors, plus any external force.

### The goal

We want to be able to identify the pressure and flow at each position (x, y) and time t, knowing only the initial conditions: flow (u, v) at each position (x, y) at time $t=0$; and boundary conditions flow (u, v) at all times t for the edges of the spatial domain (for example inlet, outlet and walls (u=v=0 at the walls because of no-slip condition)). 

NB! The specific case of Taylor-Green flow is periodic, so the boundary conditions is the periodicity of the flow u.

### Reformulating the flow with vorticity and streamfunction

TODO

### Methods of solving 2D incompressible flow equations:

Analytical
- Taylor–Green vortex (analytical solution)
- Simplified solutions for specific flow configurations

Numerical
  - Explicit
    - Forward Euler + Finite Differences
    - Runge–Kutta (RK2, RK4)
    - Projection method (pressure correction)
  - Implicit
    - Backward Euler
    - Crank–Nicolson
  - Pressure–velocity coupling
    - Projection methods
    - SIMPLE
    - PISO
       
Sample flow:
  - Taylor-Green Vortex (https://en.wikipedia.org/wiki/Taylor%E2%80%93Green_vortex; https://www.bohrium.com/en/sciencepedia/feynman/keyword/taylor%E2%80%93green_vortex)

