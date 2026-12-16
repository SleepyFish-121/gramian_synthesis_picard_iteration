# nonlinear_gramian_synthesis

Minimum-energy control synthesis for nonlinear control-affine systems

$$\dot x = N(t, x) + B(t, x)\,u, \qquad x(t_0) = x_0,\; x(t_1) = x_1,$$

by Picard iteration, written in [JAX](https://github.com/jax-ml/jax) and
[Diffrax](https://github.com/patrick-kidger/diffrax).

This is the code for [*Scalable iterative Gramian synthesis for control-affine systems*](https://arxiv.org/abs/2605.19003)
(Yu, Tamekue, Chen & Ching, 2026), developed in the [Brain Dynamics and Control Research Group](https://braindynamics.engineering.wustl.edu)
at Washington University in St. Louis. It implements the theory from two earlier papers:

- `solve_gramian_synthesis` implements the **general Gramian synthesis** map of Tamekue & Ching,
  [*Control analysis and synthesis for general control-affine systems*](https://arxiv.org/abs/2503.05606) (2025).
- `solve_almost_gramian_synthesis` implements the **minimum-energy synthesis** (Lagrange-multiplier map) of
  Tamekue, Yu & Ching, [*Minimum-energy control for control-affine systems*](https://arxiv.org/abs/2603.17933) (2026).

For reference only, `solve_shooting_synthesis` is a standard nonlinear shooting baseline (Betts, 1998). It is not
part of the Gramian synthesis method. It parametrises the control as piecewise constant on `n_segments` intervals
and solves the endpoint condition `x(T) = x_target` by Newton shooting. 

> **Note:** this repository does not include the MINDy model-fitting code or the fitted MINDy data
> (`MINDy100_001.mat`, from Chen et al., *Imaging Neuroscience* 3, 2025, doi:10.1162/imag_a_00442) used in the
> paper's high-dimensional examples. If you need them, contact Ruiqi Chen or ShiNung Ching, and place the file at
> `data/MINDy100_001.mat` to run the MINDy example.

## Installation

```bash
conda env create -f environment.yml
conda activate nonlinear_gramian_synthesis
```

Run the notebooks and scripts from the repository root, where
`nonlinear_gramian_synthesis/` can be imported directly. For GPU support, install the CUDA build of JAX
([instructions](https://docs.jax.dev/en/latest/installation.html)).

## Quick start

- [`tutorial.ipynb`](tutorial.ipynb): implement a system (a linear oscillator), steer it, and check the result against
  the closed-form minimum-energy control.
- [`demo.ipynb`](demo.ipynb): run the Gramian, almost-Gramian and shooting methods (plus feedback linearization when
  available) on every example system.

Run them from the repository root.

## Known limitations

- **Coercivity is required.** Both the general Gramian synthesis and the minimum-energy synthesis rely on a
  coercivity condition to guarantee that the iteration is well defined and converges. See
  [Tamekue & Ching (2025)](https://arxiv.org/abs/2503.05606) and
  [Tamekue, Yu & Ching (2026)](https://arxiv.org/abs/2603.17933) for the precise statements. At present, coercivity
  must be checked analytically for a given system, or may hold only locally.
- **Numerical instability when the Gramian is ill-conditioned.** A nearly singular Gramian can produce very large
  controls and a stiff ODE. This often shows up as a Diffrax error ("The maximum number of solver steps was
  reached") or as NaNs. It can be mitigated by choosing the inverse solver (`linear_solver_method`,
  `linear_solver_eps`) and keeping float64 (`jax_enable_x64`) on, but it may remain a numerical limitation.

## Citation

If you use this code, please cite the implementation paper and the underlying theory papers, and consider citing
the other works listed in [References](#references).

```bibtex
@misc{yu2026scalableiterativegramiansynthesis,
  title         = {Scalable iterative Gramian synthesis for control-affine systems},
  author        = {Zongxi Yu and Cyprien Tamekue and Ruiqi Chen and ShiNung Ching},
  year          = {2026},
  eprint        = {2605.19003},
  archivePrefix = {arXiv},
  primaryClass  = {math.OC},
  doi           = {10.48550/arXiv.2605.19003},
  url           = {https://arxiv.org/abs/2605.19003},
}

@misc{tamekue2025controlanalysissynthesis,
  title         = {Control analysis and synthesis for general control-affine systems},
  author        = {Cyprien Tamekue and ShiNung Ching},
  year          = {2025},
  eprint        = {2503.05606},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2503.05606},
  url           = {https://arxiv.org/abs/2503.05606},
}

@misc{tamekue2026minimumenergycontrol,
  title         = {Minimum-energy control for control-affine systems},
  author        = {Cyprien Tamekue and Zongxi Yu and ShiNung Ching},
  year          = {2026},
  eprint        = {2603.17933},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2603.17933},
  url           = {https://arxiv.org/abs/2603.17933},
}
```

## References

**Theory**

- C. Tamekue and S. Ching, "Control analysis and synthesis for general control-affine systems," arXiv:2503.05606,
  2025. [doi:10.48550/arXiv.2503.05606](https://doi.org/10.48550/arXiv.2503.05606)
- C. Tamekue, Z. Yu and S. Ching, "Minimum-energy control for control-affine systems," arXiv:2603.17933, 2026.
  [doi:10.48550/arXiv.2603.17933](https://doi.org/10.48550/arXiv.2603.17933)

**MINDy**

- M. F. Singh, T. S. Braver, M. W. Cole and S. Ching, "Estimation and validation of individualized dynamic brain
  models with resting state fMRI," *NeuroImage* 221:117046, 2020.
  [doi:10.1016/j.neuroimage.2020.117046](https://doi.org/10.1016/j.neuroimage.2020.117046)
- R. Chen, M. Singh, T. S. Braver and S. Ching, "Dynamical models reveal anatomically reliable attractor landscapes
  embedded in resting-state brain networks," *Imaging Neuroscience* 3, imag_a_00442, 2025.
  [doi:10.1162/imag_a_00442](https://doi.org/10.1162/imag_a_00442)

**Example systems**

- J. J. Hopfield, "Neural networks and physical systems with emergent collective computational abilities,"
  *Proceedings of the National Academy of Sciences* 79(8):2554–2558, 1982. [doi:10.1073/pnas.79.8.2554](https://doi.org/10.1073/pnas.79.8.2554) (Hopfield
  RNN, MINDy)
- A. O. Belyakov, A. P. Seyranian and A. Luongo, "Dynamics of the pendulum with periodically varying length,"
  *Physica D: Nonlinear Phenomena* 238(16):1589–1597, 2009. [doi:10.1016/j.physd.2009.04.015](https://doi.org/10.1016/j.physd.2009.04.015) (torque-controlled
  pendulum)
- J.-M. Coron, *Control and Nonlinearity*, Mathematical Surveys and Monographs, American Mathematical Society, 2007,
  Example 3.9. [doi:10.1090/surv/136](https://doi.org/10.1090/surv/136) (rigid spacecraft)

**Baselines**

- J. T. Betts, "Survey of numerical methods for trajectory optimization," *Journal of Guidance, Control, and
  Dynamics*, 21(2):193–207, 1998. [doi:10.2514/2.4231](https://doi.org/10.2514/2.4231) (shooting baseline)
- A. Isidori, *Nonlinear Control Systems*, 3rd ed., Communications and Control Engineering, Springer, London, 1995.
  [doi:10.1007/978-1-84628-615-5](https://doi.org/10.1007/978-1-84628-615-5) (feedback linearization)

**Software**

- J. Bradbury et al., "JAX: composable transformations of Python+NumPy programs," 2018.
  [github.com/jax-ml/jax](https://github.com/jax-ml/jax)
- P. Kidger, "On Neural Differential Equations," PhD thesis, University of Oxford, 2021. [doi:10.48550/arXiv.2202.02435](https://doi.org/10.48550/arXiv.2202.02435)
  (Diffrax: [github.com/patrick-kidger/diffrax](https://github.com/patrick-kidger/diffrax))

## License

[MIT](LICENSE)

---

*Last updated: 2026-12-16*
