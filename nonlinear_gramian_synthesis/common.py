import dataclasses
from typing import TypeAlias, Callable, Tuple, Optional

import diffrax as dfx
import equinox as eqx
import jax
from diffrax import diffeqsolve
from jax import Array, numpy as jnp
from jaxtyping import ArrayLike

from nonlinear_gramian_synthesis.models import AbstractControlAffineSystem
from nonlinear_gramian_synthesis.numeric import LinearSolver, make_linear_solver, make_sampled_integrator, solve_ls

ControlFn: TypeAlias = Callable[[float, ArrayLike], ArrayLike]

@dataclasses.dataclass
class ControlObjective:
    """
    A compact data class that make the synthesis process more tractable and organized.

    It contains the control problem formulation, basic numerical methods (ODE solver, sampled integrator, linear solver) and the heavily reused helper functions.
    """

    system: AbstractControlAffineSystem
    x0: Array
    x1: Array
    t0: float
    t1: float
    ODE_solver_wrapper: Callable[[dfx.ODETerm, dfx.SaveAt, Tuple, Array, float, float], dfx.Solution]
    forward: bool
    tol_x: Optional[float]
    tol_u: Optional[float]
    min_iterations: int
    max_iterations: int
    linear_solver: LinearSolver
    linear_solver_eps: float
    integrator: Callable[[Array, Array, int], Array]
    integration_ts: Array
    seed_control: ControlFn
    JPhiB_fn: Callable[[float, Array], Array]
    target_y: Array
    record_ts: Array
    interpolation_ts: Optional[Array]


def setup_control_synthesis(system: AbstractControlAffineSystem,
                            init_state: Array,
                            target_state: Array,
                            t0: float,
                            t1: float,
                            ODE_solver_wrapper: Callable,
                            seed_control: ControlFn | ArrayLike | None,
                            tol_x: Optional[float],
                            tol_u: Optional[float],
                            forward_mode: bool,
                            integration_method: str | Callable[[Array, Array, int], Array] = "simpsons",
                            integration_samples: int = 1000,
                            max_iterations: int = 30,
                            min_iterations: int = 10,
                            linear_solver_method: str | LinearSolver = "cholesky",
                            linear_solver_eps: float = 0.0,
                            record_samples: Optional[int] = None,
                            interpolation_samples: Optional[int] = None,
                            disable_jit: bool = False) -> ControlObjective:
    linear_solver = make_linear_solver(linear_solver_method)
    integrator = make_sampled_integrator(integration_method)
    if not disable_jit:
        linear_solver = eqx.filter_jit(linear_solver)
        integrator = eqx.filter_jit(intis egrator)
    integration_ts = jnp.linspace(t0, t1, integration_samples)
    if seed_control is None:
        seed_control = lambda t: jnp.zeros(system.input_dim)
    elif isinstance(seed_control, Array):
        seed_control = lambda t: seed_control  # constant control
    elif callable(seed_control):
        seed_control = seed_control
    elif isinstance(seed_control, str) and seed_control.lower() == "feedback":
        def seed_control(t):
            dx = (target_state - init_state) / (t1 - t0)
            xt = init_state + (t - t0) * dx
            return solve_ls(system.B_fn(t, xt), dx - system.N_fn(t, xt))
    else:
        raise TypeError(f"seed_control {seed_control} is not a callable")

    if record_samples is None:
        record_ts = integration_ts
    else:
        record_ts = jnp.linspace(t0, t1, record_samples)
    if interpolation_samples is None:
        interpolation_ts = None
    else:
        interpolation_ts = jnp.linspace(t0, t1, interpolation_samples)



    if forward_mode:
        def _solve_JPhiB_tau_minus_t(t, xt):
            sol, decouple_fn = solve_nominal_JPhiB(
                system,
                x0=xt,
                t0=t,
                t1=t0,
                saveat=dfx.SaveAt(t1=True),
                ODE_solver_wrapper=ODE_solver_wrapper)
            return decouple_fn(sol.ys[-1])[1]

        y = compute_forward_y(system, init_state, target_state, t0, t1, ODE_solver_wrapper)
    else:
        def _solve_JPhiB_tau_minus_t(t, xt):
            sol, decouple_fn = solve_nominal_JPhiB(
                system,
                xt,
                t0=t,
                t1=t1,
                saveat=dfx.SaveAt(t1=True),
                ODE_solver_wrapper=ODE_solver_wrapper)
            return decouple_fn(sol.ys[-1])[1]

        y = compute_backward_y(system, init_state, target_state, t0, t1, ODE_solver_wrapper)

    if disable_jit:
        solve_JPhiB_tau_minus_t = _solve_JPhiB_tau_minus_t
    else:
        solve_JPhiB_tau_minus_t = eqx.filter_jit(_solve_JPhiB_tau_minus_t)

    return ControlObjective(
        system=system,
        x0=init_state,
        x1=target_state,
        t0=t0,
        t1=t1,
        ODE_solver_wrapper=ODE_solver_wrapper,
        forward=forward_mode,
        tol_x=tol_x,
        tol_u=tol_u,
        min_iterations=min_iterations,
        max_iterations=max_iterations,
        linear_solver=linear_solver,
        linear_solver_eps=linear_solver_eps,
        integrator=integrator,
        integration_ts=integration_ts,
        seed_control=seed_control,
        JPhiB_fn=solve_JPhiB_tau_minus_t,
        target_y=y,
        record_ts=record_ts,
        interpolation_ts=interpolation_ts,
    )



def make_solver_wrapper(solver: dfx.AbstractSolver,
                        stepsize_controller: Optional[dfx.AbstractStepSizeController] = None,
                        max_steps=5000, dt0=None) -> Callable:
    def ODE_solver_wrapper(terms: dfx.ODETerm,
                       saveat: dfx.SaveAt,
                       args: Tuple,
                       y0: Array,
                       t0: float,
                       t1: float) -> dfx.Solution:
        return diffeqsolve(
            terms=terms,
            saveat=saveat,
            args=args,
            y0=y0,
            t0=t0,
            t1=t1,
            solver=solver,
            stepsize_controller=stepsize_controller,

            max_steps=max_steps, dt0=dt0
        )

    return ODE_solver_wrapper


def integrate_control_energy(u_func, ts, integrator):
    us = jax.vmap(u_func)(ts)
    integrand_u_l2 = jnp.sum(us ** 2, axis=1)
    u_l2 = integrator(integrand_u_l2, ts)
    u_l2_norm = jnp.sqrt(u_l2)
    return u_l2_norm


def integrate_gramian(ts, eval_xt, DPhiB_fn, integrator):
    DPhiBs = jax.vmap(lambda t: DPhiB_fn(t, eval_xt(t)))(ts)
    integrand = DPhiBs @ DPhiBs.mT
    M = integrator(integrand, ts)
    M = 0.5 * (M + M.T)
    return M


def compute_forward_y(system, x0, x1, t0, t1, ODE_solver_wrapper):
    sol = solve_nominal_ivp(system, x1, t1, t0, dfx.SaveAt(t1=True), ODE_solver_wrapper)
    y = sol.ys[-1] - x0
    return y


def compute_backward_y(system, x0, x1, t0, t1, ODE_solver_wrapper):
    sol = solve_nominal_ivp(system, x0, t0, t1, saveat=dfx.SaveAt(t1=True),
                            ODE_solver_wrapper=ODE_solver_wrapper)
    y = x1 - sol.ys[-1]
    return y


def solve_nominal_JPhiB(system, x0, t0, t1, saveat, ODE_solver_wrapper):
    state_dim = system.state_dim
    input_dim = system.input_dim

    def decouple_state_and_DPhiB(y):
        x = y[:state_dim]
        JPhiB = y[state_dim:state_dim * input_dim + state_dim].reshape(state_dim, input_dim)
        return x, JPhiB

    def rhs(t, y, args):
        x, JPhiB = decouple_state_and_DPhiB(y)
        dxdt = system.N_fn(t, x)
        dNdx = system.jacobian_N(t, x)
        dJPhiBdt = dNdx @ JPhiB
        return jnp.concatenate([dxdt.flatten(), dJPhiBdt.flatten()])

    y0 = jnp.concatenate([x0.flatten(), system.B_fn(t0, x0).flatten()])
    sol = ODE_solver_wrapper(
        terms=dfx.ODETerm(rhs),
        saveat=saveat,
        args=(),
        y0=y0,
        t0=t0,
        t1=t1,
    )
    return sol, decouple_state_and_DPhiB


def solve_controlled_ivp(system, x0, u_fn, t0, t1, saveat, ODE_solver_wrapper):
    def rhs(t, x, args):
        return system.F_fn(t, x, u_fn(t))

    y0 = x0
    sol = ODE_solver_wrapper(dfx.ODETerm(rhs), saveat, args=(), y0=y0, t0=t0, t1=t1)
    return sol


def solve_nominal_ivp(system, x0, t0, t1, saveat, ODE_solver_wrapper):
    def rhs(t, x, args):
        return system.N_fn(t, x)

    y0 = x0
    sol = ODE_solver_wrapper(dfx.ODETerm(rhs), saveat, args=(), y0=y0, t0=t0, t1=t1)
    return sol
