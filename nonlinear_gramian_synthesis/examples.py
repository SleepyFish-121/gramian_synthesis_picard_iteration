"""The example problems from ``demo.ipynb``, plus a helper that runs every solver on one of them.

    obj = load_example("unicycle")
    results = run_methods(obj)                      # Gramian, almost-Gramian and shooting
    results["almost_gramian"]["logs"]["||u(t)||2"]  # control energy per iteration

or in one call: ``results = run_example("unicycle")``.
"""

__all__ = ["EXAMPLES", "METHODS", "load_example", "run_methods", "run_example", "summarize", "plot_method_comparison",
           "feedback_linearization"]

import time
from pathlib import Path
from typing import Callable, Dict, Iterable

import diffrax as dfx
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

from nonlinear_gramian_synthesis.almost_gramian import solve_almost_gramian_synthesis
from nonlinear_gramian_synthesis.common import (ControlObjective, integrate_control_energy, make_solver_wrapper,
                                                setup_control_synthesis, solve_controlled_ivp)
from nonlinear_gramian_synthesis.gramian import solve_gramian_synthesis
from nonlinear_gramian_synthesis.models import (HopfieldRNN, RigidSpacecraft, SIR, TorqueControlledPendulum, Unicycle,
                                                load_mindy_model_100d)
from nonlinear_gramian_synthesis.shooting import solve_shooting_synthesis

METHODS: Dict[str, Callable] = {
    "gramian": solve_gramian_synthesis,
    "almost_gramian": solve_almost_gramian_synthesis,
    "shooting": solve_shooting_synthesis,
}


def _ode_solver(max_steps=5000, **pid_kwargs):
    pid = dict(rtol=1e-8, atol=1e-10) | pid_kwargs
    return make_solver_wrapper(solver=dfx.Dopri8(), stepsize_controller=dfx.PIDController(**pid),
                               max_steps=max_steps, dt0=None)


def _hopfield_2d(B):
    return HopfieldRNN(D=jnp.array([0.5, 0.3]), W=jnp.array([[0.5, -1.5], [1.5, -0.5]]), B=B,
                       C=jnp.zeros(2), psi=jax.nn.tanh)


# Each entry: system, endpoints, horizon, ODE solver and the solver settings used in demo.ipynb.
_EXAMPLES = {
    "hopfield_2d": lambda: dict(
        system=_hopfield_2d(jnp.array([[1.0], [0.5]])),
        init_state=jnp.array([1.0, 1.0]), target_state=jnp.array([-1.0, -1.0]), t0=0.0, t1=1.5,
        ODE_solver_wrapper=_ode_solver(max_steps=50000), tol_x=1e-8, tol_u=1e-10),
    "hopfield_2d_full": lambda: dict(
        system=_hopfield_2d(jnp.eye(2)),
        init_state=jnp.array([1.0, 1.0]), target_state=jnp.array([-1.0, -1.0]), t0=0.0, t1=1.5,
        ODE_solver_wrapper=_ode_solver(max_steps=50000), tol_x=1e-8, tol_u=1e-10),
    "hopfield_3d": lambda: dict(
        system=HopfieldRNN(D=jnp.array([0.1, 1.0, 0.25]),
                           W=jnp.array([[1.5, 0.15, 0.0], [0.375, 0.375, 0.0], [-0.75, -0.1875, 0.0]]),
                           B=jnp.array([[1.0], [0.25], [-0.5]]), C=jnp.zeros(3), psi=jax.nn.sigmoid),
        init_state=jnp.array([2.0, 4.0, -0.5]), target_state=jnp.array([-2.0, 2.0, 1.0]), t0=0.0, t1=3.0,
        ODE_solver_wrapper=_ode_solver(), tol_x=1e-10, tol_u=1e-15),
    "unicycle": lambda: dict(
        system=Unicycle(W=1),
        init_state=jnp.array([0.5, 0.25, jnp.pi / 12]), target_state=jnp.array([1.0, 0.75, jnp.pi * 4 / 3]),
        t0=0.0, t1=2.0, ODE_solver_wrapper=_ode_solver(), tol_x=1e-8, tol_u=1e-10),
    "pendulum": lambda: dict(
        system=TorqueControlledPendulum(g=9.81, l0=4.0, l1=2.0, m=1.0, nu=0.2, omega=2, psi=jnp.cos),
        init_state=jnp.array([0.0, 0.0]), target_state=jnp.array([2 * jnp.pi, 0.0]), t0=0.5, t1=1.5,
        ODE_solver_wrapper=_ode_solver(), tol_x=1e-10, tol_u=1e-15),
    "sir": lambda: dict(
        system=SIR(_lambda=1.0, beta=2.0, mu=0.2, gamma=1),
        init_state=jnp.array([1.0, 0.2, 0.1]), target_state=jnp.array([0.5, 0.25, 0.2]), t0=0.0, t1=0.5,
        ODE_solver_wrapper=_ode_solver(max_steps=50000), tol_x=1e-10, tol_u=1e-15,
        integration_samples=5000, linear_solver_eps=1e-10, interpolation_samples=8000),
    "spacecraft": lambda: dict(
        system=RigidSpacecraft(J=jnp.diag(jnp.array([10.0, 20.0, 15.0])), B_cols=jnp.eye(3)),
        init_state=jnp.array([0.3, 0.2, 0.1, 0.0, 0.0, 0.0]), target_state=jnp.zeros(6), t0=0.0, t1=5.0,
        ODE_solver_wrapper=_ode_solver(dtmin=0.1), tol_x=1e-10, tol_u=1e-15,
        linear_solver_eps=1e-10, interpolation_samples=10000),
}

_DEFAULTS = dict(seed_control=None, forward_mode=False, integration_method="simpsons", integration_samples=50000,
                 max_iterations=15, min_iterations=15, linear_solver_method="ls", linear_solver_eps=0.0,
                 record_samples=5000, interpolation_samples=None)

EXAMPLES = tuple(_EXAMPLES) + ("mindy_100",)


def load_example(name: str, mindy_path: str | Path = "data/MINDy100_001.mat", mindy_index: int = 21,
                 **overrides) -> ControlObjective:
    """Build the ``ControlObjective`` of a demo problem.

    Parameters
    ----------
    name : str
        One of ``EXAMPLES``.
    mindy_path, mindy_index : only for ``"mindy_100"``; the .mat file and which subject's model to use.
    **overrides
        Any keyword of ``setup_control_synthesis`` (e.g. ``max_iterations=10``, ``t1=2.0``), replacing the defaults.
    """
    if name == "mindy_100":
        system = load_mindy_model_100d(str(mindy_path))[mindy_index]
        cfg = dict(system=system, init_state=jnp.ones(system.state_dim),
                   target_state=-0.5 * jnp.ones(system.state_dim), t0=0.0, t1=3.0,
                   ODE_solver_wrapper=_ode_solver(rtol=1e-7, atol=1e-7), tol_x=1e-10, tol_u=1e-15,
                   integration_samples=1000, record_samples=100, interpolation_samples=1000)
    elif name in _EXAMPLES:
        cfg = _EXAMPLES[name]()
    else:
        raise KeyError(f"Unknown example {name!r}; choose from {EXAMPLES}")
    return setup_control_synthesis(**(_DEFAULTS | cfg | overrides))


def feedback_linearization(obj: ControlObjective):
    """Feedback-linearization reference, when available; otherwise ``None``.

    Forces the straight line ``x_l(t) = x0 + (t - t0)/(t1 - t0) (x1 - x0)`` by
    ``u(t) = B(t, x_l)^{-1} (dx_l/dt - N(t, x_l))``. This is exact only for a fully actuated system (B square and
    invertible along the line), so ``None`` is returned when ``input_dim != state_dim`` or B is singular at ``x0``.

    Returns
    -------
    dict or None
        ``{"logs", "result", "wall_time", "terminal_error", "energy"}``, the same format as ``run_methods`` with a
        single "iterate". ``result`` is the control function.
    """
    system = obj.system
    if system.input_dim != system.state_dim:
        return None
    if jnp.linalg.matrix_rank(system.B_fn(obj.t0, obj.x0)) < system.state_dim:
        return None
    start = time.perf_counter()
    dx = (obj.x1 - obj.x0) / (obj.t1 - obj.t0)

    def u_fn(t):
        xt = obj.x0 + (t - obj.t0) * dx
        return jnp.linalg.solve(system.B_fn(t, xt), dx - system.N_fn(t, xt))

    traj = solve_controlled_ivp(system, obj.x0, u_fn, obj.t0, obj.t1, dfx.SaveAt(ts=obj.record_ts),
                                obj.ODE_solver_wrapper).ys
    terminal_error = float(jnp.linalg.norm(obj.x1 - traj[-1]))
    energy = float(integrate_control_energy(u_fn, obj.integration_ts, obj.integrator))
    logs = {"||x_target-x_{iter}(T)||2": [terminal_error], "||u(t)||2": [energy], "x_{iter}(T)": [traj],
            "u(t)": [jax.vmap(u_fn)(obj.record_ts)], "recorded_ts": obj.record_ts}
    return dict(logs=logs, result=u_fn, wall_time=time.perf_counter() - start,
                terminal_error=terminal_error, energy=energy)


def run_methods(obj: ControlObjective, methods: Iterable[str] = tuple(METHODS), n_segments: int = 50,
                shooting_step_size: float = 1.0, with_feedback_linearization: bool = True) -> dict:
    """Run several solvers on one problem.

    Parameters
    ----------
    obj : ControlObjective
        From ``load_example`` or ``setup_control_synthesis``.
    methods : iterable of str
        Subset of ``"gramian"``, ``"almost_gramian"``, ``"shooting"``.
    n_segments : int
        Number of piecewise-constant segments for the shooting baseline.
    shooting_step_size : float
        Damping in (0, 1] on each Newton correction of the shooting baseline; 1.0 is undamped.
    with_feedback_linearization : bool
        Also add ``results["feedback_linearization"]`` when the system is fully actuated
        (see ``feedback_linearization``).

    Returns
    -------
    dict
        ``{method: {"logs", "result", "wall_time", "terminal_error", "energy"}}``. ``result`` is the solver's
        second return value: P / M for the Gramian methods, the piecewise-constant control for shooting.
        ``energy`` is the L2 norm of the final control and ``wall_time`` is in seconds, compilation included.
        A method that raises gets ``{"error", "wall_time"}`` instead.
    """
    results = {}
    for method in methods:
        if method not in METHODS:
            raise KeyError(f"Unknown method {method!r}; choose from {tuple(METHODS)}")
        kwargs = {"n_segments": n_segments, "step_size": shooting_step_size} if method == "shooting" else {}
        start = time.perf_counter()
        try:
            logs, result = METHODS[method](obj, **kwargs)
        except Exception as err:  # e.g. a singular nominal Gramian; keep the other methods' results
            results[method] = dict(error=f"{type(err).__name__}: {err}", wall_time=time.perf_counter() - start)
            continue
        wall_time = time.perf_counter() - start
        results[method] = dict(logs=logs, result=result, wall_time=wall_time,
                               terminal_error=float(logs["||x_target-x_{iter}(T)||2"][-1]),
                               energy=float(logs["||u(t)||2"][-1]))
    if with_feedback_linearization:
        fl = feedback_linearization(obj)
        if fl is not None:
            results["feedback_linearization"] = fl
    return results


def run_example(name: str, methods: Iterable[str] = tuple(METHODS), n_segments: int = 50,
                shooting_step_size: float = 1.0, with_feedback_linearization: bool = True, **overrides) -> dict:
    """``run_methods(load_example(name, **overrides), ...)``; ``overrides`` go to ``setup_control_synthesis``."""
    return run_methods(load_example(name, **overrides), methods=methods, n_segments=n_segments,
                       shooting_step_size=shooting_step_size,
                       with_feedback_linearization=with_feedback_linearization)


def summarize(results: dict) -> str:
    """One line per method: terminal error, control energy, iterations and wall time."""
    lines = [f"{'method':<24}{'||x1-x(T)||':>14}{'||u||_2':>14}{'iters':>7}{'time [s]':>10}"]
    for method, r in results.items():
        if "error" in r:
            lines.append(f"{method:<24}failed: {r['error'][:80]}")
            continue
        iters = len(r["logs"]["||u(t)||2"]) - 1
        lines.append(f"{method:<24}{r['terminal_error']:>14.3e}{r['energy']:>14.6f}{iters:>7d}{r['wall_time']:>10.1f}")
    return "\n".join(lines)


def plot_method_comparison(results: dict, title: str = "", figsize=(10, 3.5), dpi=110):
    """Terminal error and control energy per iteration, one line per method.

    The feedback-linearization reference, when present, is drawn as a dashed horizontal line.
    """
    fig, (ax_err, ax_u) = plt.subplots(1, 2, figsize=figsize, dpi=dpi, constrained_layout=True)
    for method, r in results.items():
        if "error" in r:
            continue
        if method == "feedback_linearization":  # not iterative: a horizontal reference line
            ax_err.axhline(r["terminal_error"], color="k", linestyle="--", label=method)
            ax_u.axhline(r["energy"], color="k", linestyle="--", label=method)
            continue
        err = [float(e) for e in r["logs"]["||x_target-x_{iter}(T)||2"]]
        energy = r["logs"]["||u(t)||2"]
        ax_err.semilogy(range(len(err)), err, marker=".", label=method)
        ax_u.plot(range(len(energy)), energy, marker=".", label=method)
    ax_err.set(xlabel="iteration", ylabel=r"$\|x_1 - x_k(t_1)\|_2$", title="Terminal error")
    ax_u.set(xlabel="iteration", ylabel=r"$\|u_k\|_{L^2}$", title="Control energy")
    for ax in (ax_err, ax_u):
        ax.grid(alpha=0.3)
    ax_u.legend()
    if title:
        fig.suptitle(title)
    return fig
