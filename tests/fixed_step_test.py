import jax
import numpy as np
import pytest

from classical_diffusion.langevin import (
    Adaptive,
    FixedStep,
    StepConfig,
    build_2d_triangular,
    solve_many,
)
from classical_diffusion.simulation import TimeSpan
from classical_diffusion.system import UnitSystem


def _solve_ballistic(step_config: StepConfig, t_start: float) -> np.ndarray:
    system = build_2d_triangular(
        gamma=0.0,
        temperature=1.0,
        m=1.0,
        delta_x=3.0,
        barrier_energy=2.0,
        units=UnitSystem(boltzmann=1.0, atomic_mass=1.0, angstrom=1.0),
    )
    rng = np.random.default_rng(0)
    initial = (rng.normal(size=(20, 2)), rng.normal(size=(20, 2)))
    return solve_many.call_uncached(
        system,
        TimeSpan(t_start=t_start, t_end=5.0, n_steps=5),
        initial,
        step_config=step_config,
        _key=jax.random.key(0),
    ).x_points


@pytest.mark.parametrize("t_start", [0.0, -5.0])
def test_fixed_step_is_used_without_friction(t_start: float) -> None:
    adaptive = _solve_ballistic(Adaptive(), t_start)
    fine = _solve_ballistic(FixedStep(step_size=0.02), t_start)
    coarse = _solve_ballistic(FixedStep(step_size=1.0), t_start)

    np.testing.assert_allclose(fine, adaptive, atol=1e-3)
    # A step which is too coarse to resolve the motion must show in the result
    assert np.max(np.abs(coarse - adaptive)) > 1e-2  # ruff: ignore[magic-value-comparison]
