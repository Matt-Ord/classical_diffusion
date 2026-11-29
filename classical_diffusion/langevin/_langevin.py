import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, override

import jax
import jax.numpy as jnp
import numpy as np
import scipy
import sympy as sp

from classical_diffusion.jax.langevin import (
    DEFAULT_STEP_CONFIG,
    StepConfig,
)
from classical_diffusion.jax.langevin import (
    solve_many as solve_many_jax,
)
from classical_diffusion.jax.langevin import (
    solve_many_overdamped as solve_many_overdamped_jax,
)
from classical_diffusion.langevin._sample import (
    _sample_initial_conditions,
)
from classical_diffusion.simulation import (
    SimulationResult,
    SingleSimulationResult,
    TimeSpan,
)
from classical_diffusion.system import UnitSystem
from classical_diffusion.util import _get_key, cached, hash_array, hash_key, timed

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from classical_diffusion.langevin import System


@dataclass(frozen=True, kw_only=True)
class SingleLangevinSimulationResult[S: System](SingleSimulationResult[S]):
    """Results of a single simulation of the periodic Langevin equation."""

    p_points: np.ndarray[Any, np.dtype[np.floating]]


class LangevinSimulationResult[S: System](SimulationResult[S]):
    """Results of a simulation of the periodic Langevin equation."""

    _p_points: np.ndarray[Any, np.dtype[np.floating]]

    def __init__(
        self,
        *,
        system: S,
        x_points: np.ndarray[Any, np.dtype[np.floating]],
        p_points: np.ndarray,
        times: np.ndarray,
    ) -> None:
        self._system = system
        self._x_points = x_points
        self._p_points = p_points
        self._times = times

    @property
    def p_points(self) -> np.ndarray[Any, np.dtype[np.floating]]:
        return self._p_points

    def __getitem__(self, idx: int) -> SingleLangevinSimulationResult[S]:
        """Return a single trajectory from the ensemble."""
        return SingleLangevinSimulationResult(
            system=self.system,
            times=self._times,
            x_points=self.x_points[idx],
            p_points=self.p_points[idx],
        )

    def __iter__(self) -> Iterator[SingleLangevinSimulationResult[S]]:
        """Iterate over the trajectories in the ensemble."""
        for i in range(self.x_points.shape[0]):
            yield self[i]

    @override
    def with_units(self, units: UnitSystem) -> Self:
        """Return the rescaled simulation of the system."""
        return type(self)(
            times=self.system.units.time_into(self.times, units),
            x_points=self.system.units.length_into(self.x_points, units),
            p_points=self.system.units.momentum_into(self.p_points, units),
            system=self.system.with_units(units),
        )

    @classmethod
    def from_iter(cls, results: Iterable[SingleSimulationResult[S]]) -> Self:
        results_list = list(results)
        return cls(
            times=results_list[0].times,
            x_points=np.stack([r.x_points for r in results_list]),
            p_points=np.stack(
                [
                    r.p_points
                    if isinstance(r, SingleLangevinSimulationResult)
                    else np.zeros_like(r.x_points)
                    for r in results_list
                ]
            ),
            system=results_list[0].system,
        )


def _convert_time_span(
    old: TimeSpan, old_units: UnitSystem, new_units: UnitSystem
) -> TimeSpan:
    return TimeSpan(
        t_start=old_units.time_into(old.t_start, new_units),
        t_end=old_units.time_into(old.t_end, new_units),
        n_steps=old.n_steps,
    )


def _get_max_force(system: System) -> float:
    """Find max ||F|| numerically: on a grid of starting points, then by SciPy minimization from the best.

    The origin of the built-in potentials is a stationary point, where ||F||
    has a local minimum, so a search from the origin alone finds no force.
    A periodic system is searched over a grid of its unit cell, in the
    fractional coordinates of its lattice, so the search is well scaled in
    any units. The objective is normalised by the largest force on the grid,
    so that the default tolerances of the search apply. A system whose force
    is unbounded, such as a harmonic one, returns 0.
    """
    if not system.force_expr or system.potential_expr == 0:
        return 0.0

    param_map = dict(zip(system.parameter_symbols, system.params, strict=False))
    force = sp.Matrix(system.force_expr).subs(param_map)

    # Convert the symbolic force vector into a fast numerical function
    force_fn = sp.lambdify(
        system.coordinate_symbols,
        force,
        modules=[{"DerivativeSafeMod": np.mod}, "numpy"],
    )
    n_dim = len(system.coordinate_symbols)
    lattice = getattr(system, "lattice_vectors", None)
    if lattice is None:
        return 0.0
    lattice = np.asarray(lattice, dtype=float)

    def get_force(fractions: np.ndarray) -> float:
        coords = fractions @ lattice
        return float(np.linalg.norm(np.array(force_fn(*coords), dtype=float)))

    n_grid = 16 if n_dim <= 2 else 6  # ruff:ignore[magic-value-comparison]
    axes = [np.arange(n_grid) / n_grid] * n_dim
    starts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, n_dim)
    on_grid = np.array([get_force(x0) for x0 in starts])
    force_scale = float(on_grid.max())
    if force_scale == 0 or not np.isfinite(force_scale):
        return 0.0

    def objective(fractions: np.ndarray) -> float:
        # Return negative magnitude for minimization
        return -get_force(fractions) / force_scale

    result = scipy.optimize.minimize(objective, starts[int(np.argmax(on_grid))])
    return max(force_scale, -float(result.fun) * force_scale)


def _get_langevin_units(system: System) -> UnitSystem:
    """Units scaled purely via intrinsic physical scales of V(x), T, m, and gamma."""
    # Express rates in uniform units (s^-1)
    rate_force = _get_max_force(system) / np.sqrt(system.m * system.kbt)
    rate_force = 0.0 if rate_force == np.inf else float(rate_force)
    rate_gamma = system.gamma

    # Select dominant physical rate
    # If gamma and force are both small, then dont scale the units
    # Length is velocity * time, and time is 1 / nu_0
    v_th = np.sqrt(system.kbt / system.m)
    nu_0 = max(rate_force, rate_gamma, v_th / 1.0)
    characteristic_length = v_th / nu_0

    return UnitSystem(
        boltzmann=1 / system.temperature,
        atomic_mass=system.units.atomic_mass / system.m,
        angstrom=system.units.angstrom / characteristic_length,
    )


def _convert_energy_range(
    energy_range: tuple[float, float], old_units: UnitSystem, new_units: UnitSystem
) -> tuple[float, float]:
    return (
        old_units.energy_into(energy_range[0], new_units),
        old_units.energy_into(energy_range[1], new_units),
    )


def get_random_initial_conditions(
    system: System,
    n_samples: int,
    *,
    energy_range: tuple[float, float] = (-np.inf, np.inf),
    _key: jax.Array,
) -> tuple[
    np.ndarray[Any, np.dtype[np.floating]], np.ndarray[Any, np.dtype[np.floating]]
]:
    """Get random initial conditions for a given system."""
    _key = _get_key(_key)

    x_points, p_points = _sample_initial_conditions(
        system.as_canonical(),
        n_samples,
        energy_range=energy_range,
        _key=_key,
    )
    x_points = np.array(x_points.reshape(-1, system.n_dim))
    p_points = np.array(p_points.reshape(-1, system.n_dim))
    return (x_points, p_points)


def get_random_initial_conditions_ext(
    system: System,
    n_samples: int,
    *,
    energy_range: tuple[float, float] = (-np.inf, np.inf),
    _key: jax.Array | None = None,
) -> tuple[
    np.ndarray[Any, np.dtype[np.floating]], np.ndarray[Any, np.dtype[np.floating]]
]:
    """Get random initial conditions for a given system."""
    _key = _get_key(_key)
    normalized_system = system.with_units(_get_langevin_units(system))
    x_points, p_points = get_random_initial_conditions(
        normalized_system,
        n_samples,
        energy_range=_convert_energy_range(
            energy_range, system.units, normalized_system.units
        ),
        _key=_key,
    )
    return (
        normalized_system.units.length_into(x_points, system.units),
        normalized_system.units.momentum_into(p_points, system.units),
    )


def _solve_many_path[S: System](
    system: S,
    time_span: TimeSpan,
    initial_conditions: tuple[np.ndarray, np.ndarray],
    *,
    step_config: StepConfig = DEFAULT_STEP_CONFIG,
    _key: jax.Array | None = None,
) -> Path:
    return Path(
        f"{hash(system)}_{hash(time_span)}_{hash_array(initial_conditions)}_{hash(step_config)}{hash_key(_key)}.npz"
    )


@cached(_solve_many_path)
@timed
def solve_many[S: System](
    system: S,
    time_span: TimeSpan,
    initial_conditions: tuple[
        np.ndarray[Any, np.dtype[np.floating]], np.ndarray[Any, np.dtype[np.floating]]
    ],
    *,
    step_config: StepConfig = DEFAULT_STEP_CONFIG,
    _key: jax.Array | None = None,
) -> LangevinSimulationResult[S]:
    """Solve an ensemble of ULD Langevin trajectories in parallel via jax.vmap.

    The time steps are set by ``step_config``. The default, ``Adaptive()``,
    works for any system, but samples the noise from a virtual Brownian tree,
    which is slow. When performance matters, consider
    ``FixedStep(step_size=...)``, which samples the noise independently for
    each step and is much faster.
    """
    normalized_system = system.with_units(_get_langevin_units(system)).as_canonical()
    xs0_jax = jnp.asarray(
        system.units.length_into(initial_conditions[0], normalized_system.units)
    )
    ps0_jax = jnp.asarray(
        system.units.momentum_into(initial_conditions[1], normalized_system.units)
    )

    times, xs_batch, ps_batch = solve_many_jax(
        normalized_system,
        _convert_time_span(time_span, system.units, normalized_system.units),
        (xs0_jax, ps0_jax),
        step_config=step_config,
        _key=_get_key(_key),
    )

    return LangevinSimulationResult(
        times=normalized_system.units.time_into(np.array(times), system.units),
        x_points=normalized_system.units.length_into(np.array(xs_batch), system.units),
        p_points=normalized_system.units.momentum_into(
            np.array(ps_batch), system.units
        ),
        system=system,
    )


def _solve_single_path[S: System](
    system: S,
    time_span: TimeSpan,
    initial_condition: tuple[np.ndarray, np.ndarray],
    *,
    step_config: StepConfig = DEFAULT_STEP_CONFIG,
    _key: jax.Array | None = None,
) -> Path:
    return Path(
        f"{system.__class__.__name__}_{hash(system)}_{hash(time_span)}_{hash_array(initial_condition)}_{hash(step_config)}{hash_key(_key)}.npz"
    )


@cached(_solve_single_path)
@timed
def solve_single[S: System](
    system: S,
    time_span: TimeSpan,
    initial_condition: tuple[
        np.ndarray[Any, np.dtype[np.floating]], np.ndarray[Any, np.dtype[np.floating]]
    ],
    *,
    step_config: StepConfig = DEFAULT_STEP_CONFIG,
    _key: jax.Array | None = None,
) -> SingleLangevinSimulationResult[S]:
    """Solve the ULD Langevin equation for a single trajectory via vmap.

    The time steps are set by ``step_config``. The default, ``Adaptive()``,
    works for any system, but samples the noise from a virtual Brownian tree,
    which is slow. When performance matters, consider
    ``FixedStep(step_size=...)``, which samples the noise independently for
    each step and is much faster.
    """
    return solve_many.call_uncached(
        system,
        time_span,
        (
            np.array([initial_condition[0]]),
            np.array([initial_condition[1]]),
        ),
        step_config=step_config,
        _key=_key,
    )[0]


def _solve_ensemble_path[S: System](
    system: S,
    time_span: TimeSpan,
    n_samples: int,
    *,
    step_config: StepConfig = DEFAULT_STEP_CONFIG,
    energy_range: tuple[float, float] = (-np.inf, np.inf),
    _key: jax.Array | None = None,
) -> Path:
    return Path(
        f"solve_ensemble_{system.__class__.__name__}_{hash(system)}_{hash(time_span)}_{n_samples}_{energy_range[0]}_{energy_range[1]}_{hash(step_config)}{hash_key(_key)}.npz"
    )


@cached(_solve_ensemble_path)
@timed
def solve_ensemble[S: System](
    system: S,
    time_span: TimeSpan,
    n_samples: int,
    *,
    step_config: StepConfig = DEFAULT_STEP_CONFIG,
    energy_range: tuple[float, float] = (-np.inf, np.inf),
    _key: jax.Array | None = None,
) -> LangevinSimulationResult[S]:
    """Solve an ensemble of trajectories.

    The time steps are set by ``step_config``. The default, ``Adaptive()``,
    works for any system, but samples the noise from a virtual Brownian tree,
    which is slow. When performance matters, consider
    ``FixedStep(step_size=...)``, which samples the noise independently for
    each step and is much faster.
    """
    _key = _get_key(_key)

    simulated_system = system.with_units(_get_langevin_units(system)).as_canonical()
    out = solve_many.call_uncached(
        simulated_system,
        _convert_time_span(time_span, system.units, simulated_system.units),
        get_random_initial_conditions(
            simulated_system,
            n_samples,
            energy_range=_convert_energy_range(
                energy_range, system.units, simulated_system.units
            ),
            _key=_key,
        ),
        step_config=step_config,
        _key=_key,
    ).with_units(system.units)
    return LangevinSimulationResult[S](
        times=out.times, x_points=out.x_points, p_points=out.p_points, system=system
    )


@timed
def solve_single_ballistic[S: System](
    system: S,
    time_span: TimeSpan,
    initial_condition: tuple[
        np.ndarray[Any, np.dtype[np.floating]], np.ndarray[Any, np.dtype[np.floating]]
    ],
    *,
    _key: jax.Array | None = None,
) -> SingleLangevinSimulationResult[S]:
    """Solve a single ballistic trajectory.

    The trajectories are solved with the default step configuration of the
    stochastic solver, ``Adaptive()``, with the friction set to zero. Even
    without noise, the adaptive solve samples a virtual Brownian tree, so it
    is slow for long or large ensembles. A fixed step cannot yet be chosen
    here. When performance matters, ``solve_many`` or ``solve_ensemble`` with
    ``gamma = 0`` and ``step_config=FixedStep(step_size=...)`` solves the same
    dynamics.
    """
    out = solve_single.call_uncached(
        dataclasses.replace(system.as_canonical(), gamma=0.0),
        time_span,
        initial_condition,
        _key=_key,
    )

    return SingleLangevinSimulationResult(
        times=out.times,
        x_points=out.x_points,
        p_points=out.p_points,
        system=system,
    )


def _solve_many_ballistic_path[S: System](
    system: S,
    time_span: TimeSpan,
    initial_conditions: tuple[
        np.ndarray[Any, np.dtype[np.floating]], np.ndarray[Any, np.dtype[np.floating]]
    ],
    *,
    _key: jax.Array | None = None,
) -> Path:
    return Path(
        f"many_ballistic_{hash(system)}_{hash(time_span)}_{hash_array(initial_conditions)}{hash_key(_key)}.npz"
    )


@cached(_solve_many_ballistic_path)
@timed
def solve_many_ballistic[S: System](
    system: S,
    time_span: TimeSpan,
    initial_conditions: tuple[
        np.ndarray[Any, np.dtype[np.floating]], np.ndarray[Any, np.dtype[np.floating]]
    ],
    *,
    _key: jax.Array | None = None,
) -> LangevinSimulationResult[S]:
    """Solve many ballistic trajectories in parallel via jax.vmap.

    The trajectories are solved with the default step configuration of the
    stochastic solver, ``Adaptive()``, with the friction set to zero. Even
    without noise, the adaptive solve samples a virtual Brownian tree, so it
    is slow for long or large ensembles. A fixed step cannot yet be chosen
    here. When performance matters, ``solve_many`` or ``solve_ensemble`` with
    ``gamma = 0`` and ``step_config=FixedStep(step_size=...)`` solves the same
    dynamics.
    """
    simulated_system = system.as_canonical()
    out = solve_many.call_uncached(
        dataclasses.replace(simulated_system, gamma=0.0),
        time_span,
        initial_conditions,
        _key=_key,
    )

    return LangevinSimulationResult(
        times=out.times,
        x_points=out.x_points,
        p_points=out.p_points,
        system=system,
    )


def _solve_ensemble_ballistic_path[S: System](
    system: S,
    time_span: TimeSpan,
    n_samples: int,
    *,
    step_config: StepConfig = DEFAULT_STEP_CONFIG,
    energy_range: tuple[float, float] = (-np.inf, np.inf),
    _key: jax.Array | None = None,
) -> Path:
    # The default step is left out, so that existing caches remain valid
    step = "" if step_config == DEFAULT_STEP_CONFIG else f"_{hash(step_config)}"
    return Path(
        f"solve_ensemble_ballistic_{system.__class__.__name__}_{hash(system)}_{hash(time_span)}_{n_samples}_{energy_range[0]}_{energy_range[1]}{step}{hash_key(_key)}.npz"
    )


@cached(_solve_ensemble_ballistic_path)
@timed
def solve_ensemble_ballistic[S: System](
    system: S,
    time_span: TimeSpan,
    n_samples: int,
    *,
    step_config: StepConfig = DEFAULT_STEP_CONFIG,
    energy_range: tuple[float, float] = (-np.inf, np.inf),
    _key: jax.Array | None = None,
) -> LangevinSimulationResult[S]:
    """Solve an ensemble of ballistic trajectories in parallel via jax.vmap.

    The trajectories are solved with the stochastic solver, with the friction
    set to zero. The time steps are set by ``step_config``. Even without
    noise, the default, ``Adaptive()``, samples a virtual Brownian tree, so it
    is slow for long or large ensembles. When performance matters, consider
    ``FixedStep(step_size=...)``, which is much faster.
    """
    _key = _get_key(_key)

    simulated_system = system.with_units(_get_langevin_units(system)).as_canonical()
    out = solve_ensemble.call_uncached(
        dataclasses.replace(simulated_system, gamma=0.0),
        _convert_time_span(time_span, system.units, simulated_system.units),
        n_samples=n_samples,
        step_config=step_config,
        energy_range=_convert_energy_range(
            energy_range, system.units, simulated_system.units
        ),
        _key=_key,
    ).with_units(system.units)

    return LangevinSimulationResult[S](
        times=out.times, x_points=out.x_points, p_points=out.p_points, system=system
    )


def _get_overdamped_langevin_units(system: System) -> UnitSystem:
    """Units scaled for the overdamped Langevin equation, dx = (F(x) / m gamma) dt + sqrt(2 k_B T / m gamma) dW.

    The unit of time is 1 / nu_0, nu_0 the larger of the friction and the
    rate at which a well relaxes, about F_max^2 / (m k_B T gamma), the square
    of the force rate of `_get_langevin_units` over the friction: with 1 / gamma
    alone a step of `FixedStep` was 60 times the relaxation time of a cosine
    of 3 k_B T at the friction of lithium on Cu(111).
    """
    rate_force = _get_max_force(system) / np.sqrt(system.m * system.kbt)
    rate_force = 0.0 if rate_force == np.inf else float(rate_force)
    nu_0 = max(system.gamma, rate_force**2 / system.gamma)
    characteristic_length = np.sqrt(system.kbt / system.m) / nu_0
    return UnitSystem(
        boltzmann=1 / system.temperature,
        atomic_mass=system.units.atomic_mass / system.m,
        angstrom=system.units.angstrom / characteristic_length,
    )


def _solve_many_overdamped_path[S: System](
    system: S,
    time_span: TimeSpan,
    initial_conditions: tuple[
        np.ndarray[Any, np.dtype[np.floating]], np.ndarray[Any, np.dtype[np.floating]]
    ],
    *,
    step_config: StepConfig = DEFAULT_STEP_CONFIG,
    _key: jax.Array | None = None,
) -> Path:
    return Path(
        f"overdamped_v2_{hash(system)}_{hash(time_span)}_{hash_array(initial_conditions)}_{hash(step_config)}{hash_key(_key)}.npz"
    )


@cached(_solve_many_overdamped_path)
@timed
def solve_many_overdamped[S: System](
    system: S,
    time_span: TimeSpan,
    initial_conditions: tuple[
        np.ndarray[Any, np.dtype[np.floating]], np.ndarray[Any, np.dtype[np.floating]]
    ],
    *,
    step_config: StepConfig = DEFAULT_STEP_CONFIG,
    _key: jax.Array | None = None,
) -> LangevinSimulationResult[S]:
    """Solve an ensemble of overdamped Langevin trajectories in parallel via jax.vmap.

    The time steps are set by ``step_config``. The default, ``Adaptive()``,
    works for any system, but samples the noise from a virtual Brownian tree,
    which is slow. When performance matters, consider
    ``FixedStep(step_size=...)``, which samples the noise independently for
    each step and is much faster.
    """
    simulated_system = system.with_units(
        _get_overdamped_langevin_units(system)
    ).as_canonical()
    times, x_points, p_points = solve_many_overdamped_jax(
        simulated_system,
        _convert_time_span(time_span, system.units, simulated_system.units),
        initial_conditions=(
            jnp.asarray(
                system.units.length_into(initial_conditions[0], simulated_system.units)
            ),
            jnp.asarray(
                system.units.momentum_into(
                    initial_conditions[1], simulated_system.units
                )
            ),
        ),
        step_config=step_config,
        _key=_get_key(_key),
    )

    return LangevinSimulationResult(
        times=simulated_system.units.time_into(np.array(times), system.units),
        x_points=simulated_system.units.length_into(np.array(x_points), system.units),
        p_points=simulated_system.units.momentum_into(
            np.zeros_like(p_points), system.units
        ),
        system=system,
    )


def _solve_ensemble_overdamped_path[S: System](
    system: S,
    time_span: TimeSpan,
    n_samples: int,
    *,
    step_config: StepConfig = DEFAULT_STEP_CONFIG,
    energy_range: tuple[float, float] = (-np.inf, np.inf),
    _key: jax.Array | None = None,
) -> Path:
    return Path(
        f"overdamped_ensemble_v2_{hash(system)}_{hash(time_span)}_{n_samples}_{energy_range[0]}_{energy_range[1]}_{hash(step_config)}{hash_key(_key)}.npz"
    )


@cached(_solve_ensemble_overdamped_path)
@timed
def solve_ensemble_overdamped[S: System](
    system: S,
    time_span: TimeSpan,
    n_samples: int,
    *,
    step_config: StepConfig = DEFAULT_STEP_CONFIG,
    energy_range: tuple[float, float] = (-np.inf, np.inf),
    _key: jax.Array | None = None,
) -> LangevinSimulationResult[S]:
    """Solve an ensemble of overdamped Langevin trajectories in parallel via jax.vmap.

    The time steps are set by ``step_config``. The default, ``Adaptive()``,
    works for any system, but samples the noise from a virtual Brownian tree,
    which is slow. When performance matters, consider
    ``FixedStep(step_size=...)``, which samples the noise independently for
    each step and is much faster.
    """
    _key = _get_key(_key)
    # solve_many_overdamped converts to the simulation units once: a system
    # converted already has no lattice, so its units would lose the force rate
    result = solve_many_overdamped.call_uncached(
        system,
        time_span,
        initial_conditions=get_random_initial_conditions_ext(
            system, n_samples, energy_range=energy_range, _key=_key
        ),
        step_config=step_config,
        _key=_key,
    )

    return LangevinSimulationResult(
        times=result.times,
        x_points=result.x_points,
        p_points=result.p_points,
        system=system,
    )
