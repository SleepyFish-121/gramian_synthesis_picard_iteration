"""Nonlinear shooting baseline with piecewise-constant controls.

Note: this module is included for reference only, as a standard baseline to compare against. It is not part of
the Gramian synthesis method of this package; see ``gramian.py`` and ``almost_gramian.py`` for that.

Reference
---------
J. T. Betts, "Survey of numerical methods for trajectory optimization," Journal of Guidance, Control, and
Dynamics, 21(2):193-207, 1998. doi:10.2514/2.4231

"""

import dataclasses

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from nonlinear_gramian_synthesis.common import ControlObjective, solve_controlled_ivp


@dataclasses.dataclass
class PiecewiseConstantControl:
    """``u(t) = values[k]`` for ``t`` in ``[edges[k], edges[k+1])``. The last segment includes ``t1``."""

    edges: Array  # (K + 1,)
    values: Array  # (K, m)

    def __call__(self, t):
        k = jnp.clip(jnp.searchsorted(self.edges, t, side="right") - 1, 0, self.values.shape[0] - 1)
        return self.values[k]

    def energy(self) -> Array:
        dt = jnp.diff(self.edges)
        return jnp.sqrt(jnp.sum(dt[:, None] * self.values ** 2))


def make_shooting_map(obj: ControlObjective, edges: Array):
    system = obj.system

    def rhs(t, x, u):
        return system.F_fn(t, x, u)

    term = dfx.ODETerm(rhs)

    def shoot(U):
        def segment(x, inputs):
            ta, tb, u = inputs
            sol = obj.ODE_solver_wrapper(term, dfx.SaveAt(t1=True), u, x, ta, tb)
            return sol.ys[-1], None

        xT, _ = jax.lax.scan(segment, obj.x0, (edges[:-1], edges[1:], U))
        return xT

    return shoot


def solve_shooting_synthesis(control_obj: ControlObjective, n_segments: int = 50, step_size: float = 1.0):
    """Reference baseline: reach the target by Newton shooting over piecewise-constant controls.

    Included for comparison only; it does not minimise energy. See the module docstring for the reference.

    Uses the same problem, ODE solver, linear solver, tolerances and iteration limits as
    ``solve_gramian_synthesis`` / ``solve_almost_gramian_synthesis``. The seed control is sampled at the segment
    midpoints.

    Parameters
    ----------
    control_obj : ControlObjective
        Built with ``setup_control_synthesis``.
    n_segments : int
        Number of constant-control segments K. The search space has dimension K * input_dim.
    step_size : float
        Damping in (0, 1] on the Newton correction. 1.0 is the undamped iteration.

    Returns
    -------
    logs : dict
        Same keys as the other solvers: ``"||x_target-x_{iter}(T)||2"``, ``"||u(t)||2"``, ``"x_{iter}(T)"``
        (trajectory at ``recorded_ts``), ``"u(t)"``, ``"recorded_ts"``, plus ``"nominal_trajectory"`` and
        ``"nominal_error"``.
    u : PiecewiseConstantControl
        The final control.
    """
    obj = control_obj
    edges = jnp.linspace(obj.t0, obj.t1, n_segments + 1)
    shoot = make_shooting_map(obj, edges)
    shoot_and_jac = eqx.filter_jit(lambda U: (shoot(U), jax.jacrev(lambda v: shoot(v.reshape(U.shape)))(U.ravel())))

    @eqx.filter_jit
    def newton_correction(U, xT, J):
        lam = obj.linear_solver(J @ J.T, obj.x1 - xT, obj.linear_solver_eps)
        return (J.T @ lam).reshape(U.shape)

    def record(logs, u, xT):
        traj = solve_controlled_ivp(obj.system, obj.x0, u, obj.t0, obj.t1, dfx.SaveAt(ts=obj.record_ts),
                                    obj.ODE_solver_wrapper).ys
        logs["x_{iter}(T)"].append(jax.device_get(traj))
        logs["u(t)"].append(jax.device_get(jax.vmap(u)(obj.record_ts)))
        logs["||x_target-x_{iter}(T)||2"].append(jax.device_get(jnp.linalg.norm(obj.x1 - xT)))
        logs["||u(t)||2"].append(float(u.energy()))

    logs = {"mode": "shooting", "n_segments": n_segments, "||x_target-x_{iter}(T)||2": [], "||u(t)||2": [],
            "||u(t)||'2": [], "x_{iter}(T)": [], "u(t)": [], "recorded_ts": obj.record_ts}

    nominal = shoot(jnp.zeros((n_segments, obj.system.input_dim)))
    logs["nominal_error"] = jnp.linalg.norm(obj.x1 - nominal)
    logs["nominal_trajectory"] = solve_controlled_ivp(
        obj.system, obj.x0, lambda t: jnp.zeros(obj.system.input_dim), obj.t0, obj.t1,
        dfx.SaveAt(ts=obj.record_ts), obj.ODE_solver_wrapper).ys

    midpoints = 0.5 * (edges[:-1] + edges[1:])
    U = jax.vmap(obj.seed_control)(midpoints).reshape(n_segments, obj.system.input_dim)
    xT, J = shoot_and_jac(U)
    record(logs, PiecewiseConstantControl(edges, U), xT)
    jax.debug.print("Seed control:\n||x_target-x_0(T)||2 {err:.5e} | ||u_0(t)||2: {u:.5e}\n" + "---" * 50,
                    err=logs["||x_target-x_{iter}(T)||2"][-1], u=logs["||u(t)||2"][-1])

    for it in range(1, obj.max_iterations + 1):
        U_new = U + step_size * newton_correction(U, xT, J)
        diff_u = jnp.max(jnp.abs(U_new - U))
        U = U_new
        xT, J = shoot_and_jac(U)
        record(logs, PiecewiseConstantControl(edges, U), xT)
        err = logs["||x_target-x_{iter}(T)||2"][-1]
        jax.debug.print("Iteration {it}:\n||x_target-x_{it}(T)||2: {err:.5e} | ||u_{it}(t)||2: {u:.5e} | "
                        "||U_{it}-U_{prev}||_inf: {d:.5e}\n" + "---" * 50,
                        it=it, prev=it - 1, err=err, u=logs["||u(t)||2"][-1], d=diff_u)
        if it >= obj.min_iterations and (
                (obj.tol_x is not None and err < obj.tol_x) or (obj.tol_u is not None and diff_u < obj.tol_u)):
            break

    return logs, PiecewiseConstantControl(edges, U)
