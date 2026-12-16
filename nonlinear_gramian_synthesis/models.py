from __future__ import annotations

from abc import ABC, abstractmethod
from functools import cached_property
from typing import Callable, TypeAlias, override

import equinox as eqx
import jax
import jax.numpy as jnp
import scipy
from jaxtyping import Array, Float

AffineDriftDynamics: TypeAlias = Callable[[float, Array], Array]
AffineControlDynamics: TypeAlias = Callable[[float, Array, Array], Array]


def load_mindy_model_100d(mat_path, beta=20.0 / 3.0, B=None):
    """Load 100-region MINDy models (one per subject) from a .mat file with an ``allMdl`` array.

    The model parameters (D, W, alpha) are estimated from resting-state fMRI in
    R. Chen, M. Singh, T. S. Braver and S. Ching, "Dynamical models reveal anatomically reliable attractor
    landscapes embedded in resting-state brain networks," Imaging Neuroscience 3, imag_a_00442, 2025.
    doi:10.1162/imag_a_00442. The data file is not distributed with this repository.

    Parameters
    ----------
    mat_path : str
        Path to the .mat file, e.g. ``data/MINDy100_001.mat``.
    beta : float
        Sigmoid slope shared by all regions.
    B : Array, optional
        Input matrix (100, m). Defaults to the identity (every region actuated).

    Returns
    -------
    list of MINDyfMRI
    """
    data = scipy.io.loadmat(mat_path)["allMdl"].flatten()
    N_models = data.shape[0]
    models = []
    if B is None:
        B = jnp.eye(100)
    for i in range(N_models):
        D = jnp.array(data[i][0, 0]["D"]).reshape(-1)
        W = jnp.array(data[i][0, 0]["W"])
        alpha = jnp.array(data[i][0, 0]["alpha"]).reshape(-1)
        _beta = beta * jnp.ones_like(alpha)
        state_dim = D.shape[0]
        C = jnp.zeros(state_dim)
        model = MINDyfMRI(D, W, B, C, alpha, _beta)
        models.append(model)
    return models

class AbstractControlAffineSystem(eqx.Module, ABC):
    @abstractmethod
    def state_dim(self) -> int:
        raise NotImplementedError("Requires implementation of state_dim property")

    @abstractmethod
    def input_dim(self) -> int:
        raise NotImplementedError("Requires implementation of input_dim property")

    @abstractmethod
    def N_fn(self, t: float, x: Array) -> Array:
        raise NotImplementedError("Requires implementation of N_fn")

    @abstractmethod
    def B_fn(self, t: float, x: Array) -> Array:
        raise NotImplementedError("Requires implementation of B_fn")

    def F_fn(self, t: float, x: Array, u: Array) -> Array:
        return self.N_fn(t, x) + self.B_fn(t, x) @ u

    @cached_property
    def jacobian_N(self):
        return jax.jacfwd(self.N_fn, argnums=1)

    @cached_property
    def jacobian_F(self):
        return jax.jacfwd(self.F_fn, argnums=1)


class VanDerPol(AbstractControlAffineSystem):
    mu: float

    @property
    def state_dim(self) -> int:
        return 2

    @property
    def input_dim(self) -> int:
        return 1

    def N_fn(self, t: float, x: Array) -> Array:
        return jnp.array([x[1], self.mu * (1 - x[0] ** 2) * x[1] - x[0]])

    def B_fn(self, t: float, x: Array) -> Array:
        return jnp.array([[0.0], [1.0]])

class LinearSystem(AbstractControlAffineSystem):
    A: Array
    B: Array

    @property
    def state_dim(self) -> int:
        return self.A.shape[0]

    @property
    def input_dim(self) -> int:
        return self.B.shape[1]

    def N_fn(self, t: float, x: Array) -> Array:
        return self.A @ x

    def B_fn(self, t: float, x: Array) -> Array:
        return self.B

    @override
    def jacobian_N(self) -> Array:
        return self.A

    @override
    def jacobian_F(self) -> Array:
        return self.A


class HopfieldRNN(AbstractControlAffineSystem):
    """J. J. Hopfield, "Neural networks and physical systems with emergent collective computational abilities,"
    Proceedings of the National Academy of Sciences 79(8):2554-2558, 1982. doi:10.1073/pnas.79.8.2554"""

    D: Array
    W: Array
    B: Array
    C: Array
    psi: Callable

    @property
    def state_dim(self) -> int:
        return self.D.shape[0]

    @property
    def input_dim(self) -> int:
        return self.B.shape[1]

    def N_fn(self, t: float, x: Array) -> Array:
        return -self.D * x + self.W @ self.psi(x) + self.C

    def B_fn(self, t: float, x: Array) -> Array:
        return self.B


class MINDyfMRI(AbstractControlAffineSystem):
    """Hopfield-type network: J. J. Hopfield, "Neural networks and physical systems with emergent collective computational abilities,"
    Proceedings of the National Academy of Sciences 79(8):2554-2558, 1982. doi:10.1073/pnas.79.8.2554

    Parameters estimated from resting-state fMRI: R. Chen, M. Singh, T. S. Braver and S. Ching, "Dynamical models
    reveal anatomically reliable attractor landscapes embedded in resting-state brain networks," Imaging Neuroscience
    3, imag_a_00442, 2025. doi:10.1162/imag_a_00442."""

    D: Array
    W: Array
    B: Array
    C: Array
    Alpha: Array
    Beta: Array

    @property
    def state_dim(self) -> int:
        return self.D.shape[0]

    @property
    def input_dim(self) -> int:
        return self.B.shape[1]

    def N_fn(self, t: float, x: Array) -> Array:
        def psi(x, alpha, beta):
            s1 = jnp.sqrt(alpha ** 2 + (beta * x + 0.5) ** 2)
            s2 = jnp.sqrt(alpha ** 2 + (beta * x - 0.5) ** 2)
            return s1 - s2

        return -self.D * x + self.W @ psi(x, self.Alpha, self.Beta) + self.C

    def B_fn(self, t: float, x: Array) -> Array:
        return self.B

    def submodel(self, index: Array):
        """Return a submodel retaining only the nodes specified by index.

        Args:
            index: 1D integer array of node indices to retain.

        Returns:
            A new MINDyfMRI with state restricted to the selected nodes.
        """
        return MINDyfMRI(
            D=self.D[index],
            W=self.W[jnp.ix_(index, index)],
            B=self.B[index],
            C=self.C[index],
            Alpha=self.Alpha[index],
            Beta=self.Beta[index],
        )

    def random_submodel(self, n: int, key: Array):
        """Return a submodel with n randomly selected nodes.

        Args:
            n  : number of nodes to retain.
            key: JAX random key.

        Returns:
            A new MINDyfMRI restricted to n randomly chosen nodes.
        """
        index = jax.random.choice(
            key, self.state_dim, shape=(n,), replace=False
        )
        index = jnp.sort(index)  # preserve anatomical ordering
        return self.submodel(index)

class Pendulum(AbstractControlAffineSystem):
    g: float
    l: float
    m: float
    lam: float

    @property
    def state_dim(self) -> int:
        return 2

    @property
    def input_dim(self) -> int:
        return 1

    def N_fn(self, t: float, x: Array) -> Array:
        a = self.g / self.l
        b = 1 / (self.m * self.l ** 2)
        gamma = self.lam * b
        return jnp.array([x[1], -a * jnp.sin(x[0]) - gamma * x[1]])

    def B_fn(self, t: float, x: Array) -> Array:
        b = 1 / (self.m * self.l ** 2)
        return jnp.array([[0], [b]])


class TorqueControlledPendulum(AbstractControlAffineSystem):
    """A. O. Belyakov, A. P. Seyranian and A. Luongo, "Dynamics of the pendulum with periodically varying length,"
    Physica D: Nonlinear Phenomena 238(16):1589-1597, 2009, Section 2.
    doi:10.1016/j.physd.2009.04.015"""

    g: float
    l0: float
    l1: float
    m: float
    nu: float
    omega: float

    psi: Callable[[Float], Float]

    @property
    def epsilon(self):
        return self.l1 / self.l0

    @property
    def omega0(self):
        return jnp.sqrt(self.g / self.l0)

    @property
    def beta(self):
        return self.nu / (self.m * self.omega0)

    @property
    def lambda_(self):
        return self.omega0 / self.omega

    @property
    def state_dim(self):
        return 2

    @property
    def input_dim(self):
        return 1

    def a(self, t):
        return self.lambda_ ** 2.0 * self.b(t) ** (1 / 2)

    def b(self, t):
        return (1.0 + self.epsilon * self.psi(t)) ** -2

    def gamma(self, t):
        return 2.0 * self.epsilon * self.b(t) * jax.jacfwd(self.psi)(t) + self.beta * self.lambda_

    def N_fn(self, t, x):
        return jnp.array([x[1], -self.a(t) * jnp.sin(x[0]) - self.gamma(t) * x[1]]).reshape(-1)

    def B_fn(self, t, x):
        b = self.b(t)
        return jnp.array([[0], [b]])
class Unicycle(AbstractControlAffineSystem):
    W: float

    @property
    def state_dim(self) -> int:
        return 3

    @property
    def input_dim(self) -> int:
        return 2

    def N_fn(self, t: float, x: Array) -> Array:
        return jnp.array([0, 0, 0])

    def B_fn(self, t: float, x: Array) -> Array:
        return jnp.array([[jnp.cos(x[2]), 0], [jnp.sin(x[2]), 0], [0, self.W]])


class SIR(AbstractControlAffineSystem):
    _lambda: float
    mu: float
    beta: float
    gamma: float

    @property
    def state_dim(self) -> int:
        return 3

    @property
    def input_dim(self) -> int:
        return 1

    @property
    def R0(self) -> float:
        return self.beta / self.gamma

    @property
    def epidemic_threshold(self) -> float:
        return 1.0 / self.R0

    @property
    def herd_immunity_threshold(self) -> float:
        return 1.0 - self.epidemic_threshold

    def N_fn(self, t: float, x: Array) -> Array:
        S, I, R = x

        incidence = self.beta * S * I

        dS = self._lambda - incidence - self.mu * S
        dI = incidence - (self.mu + self.gamma) * I
        dR = self.gamma * I - self.mu * R

        return jnp.array([dS, dI, dR])

    def B_fn(self, t: float, x: Array) -> Array:
        S, I, R = x
        return jnp.array([[-S], [0], [0]])


class RigidSpacecraft(AbstractControlAffineSystem):
    """J.-M. Coron, *Control and Nonlinearity*, Mathematical Surveys and Monographs, American Mathematical Society,
    2007, Example 3.9. doi:10.1090/surv/136"""

    J: Array  # (3, 3) inertia matrix
    B_cols: Array  # (3, m) torque-direction columns

    @property
    def state_dim(self) -> int:
        return 6

    @property
    def input_dim(self) -> int:
        return self.B_cols.shape[1]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _S(omega: Array) -> Array:
        """Skew-symmetric (wedge) matrix S(omega), eq. (3.13)."""
        w1, w2, w3 = omega
        return jnp.array([
            [0.0, w3, -w2],
            [-w3, 0.0, w1],
            [w2, -w1, 0.0],
        ])

    @staticmethod
    def _A(eta: Array) -> Array:
        """Kinematic map A(eta), eq. (3.14).

        eta = (phi, theta, psi)  — roll, pitch, yaw (ZYX convention).
        Singular when cos(phi) = 0  (phi = ±pi/2).
        """
        phi, theta, _ = eta
        cos_phi = jnp.cos(phi)
        sin_phi = jnp.sin(phi)
        cos_theta = jnp.cos(theta)
        sin_theta = jnp.sin(theta)
        tan_phi = sin_phi / cos_phi  # intentionally un-clipped for exact eqs

        return jnp.array([
            [cos_theta, 0.0, sin_theta],
            [sin_theta * tan_phi, 1.0, -cos_theta * tan_phi],
            [-sin_theta / cos_phi, 0.0, cos_theta / cos_phi],
        ])

    # ------------------------------------------------------------------
    # Control-affine components
    # ------------------------------------------------------------------

    def N_fn(self, t: float, x: Array) -> Array:
        """Drift vector field (unforced dynamics)."""
        eta = x[:3]  # (phi, theta, psi)
        omega = x[3:]  # (w1, w2, w3)

        eta_dot = self._A(eta) @ omega
        omega_dot = jnp.linalg.inv(self.J) @ (self._S(omega) @ self.J @ omega)

        return jnp.concatenate([eta_dot, omega_dot])

    def B_fn(self, t: float, x: Array) -> Array:
        """Input matrix B(t, x) — constant (state-independent).

        Shape: (6, m).
        Upper 3 rows are zero (control enters only the omega equation).
        Lower 3 rows are J^{-1} @ B_cols.
        """
        upper = jnp.zeros((3, self.input_dim))
        lower = jnp.linalg.inv(self.J) @ self.B_cols  # (3, m)
        return jnp.concatenate([upper, lower], axis=0)
