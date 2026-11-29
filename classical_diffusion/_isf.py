from typing import Any

import jax.numpy as jnp
import numpy as np

from classical_diffusion._results import RmsResult, get_unit_vector_along_direction
from classical_diffusion.jax.analysis import get_pairwise_isf as get_pairwise_isf_jax
from classical_diffusion.simulation import IsfResult, SimulationResult


def _get_origin_isf(
    positions: np.ndarray[Any, np.dtype[np.floating]],
    delta_k: tuple[float, ...],
    *,
    origin_idx: int,
) -> np.ndarray[Any, np.dtype[np.complex128]]:
    """Get the ISF of each trajectory, with respect to its position at the origin."""
    phase = np.einsum(
        "i,...ij->...j",
        delta_k,
        positions - positions[..., origin_idx].reshape((*positions.shape[:-1], 1)),
    )
    return np.exp(1j * phase)


def _get_pairwise_isf(
    positions: np.ndarray[Any, np.dtype[np.floating]],
    delta_k: tuple[float, ...],
) -> np.ndarray[Any, np.dtype[np.complex128]]:
    """Get the ISF of each trajectory, from the pairwise correlation of its positions."""
    return np.array(get_pairwise_isf_jax(jnp.array(positions), jnp.asarray(delta_k)))


def get_isf(
    result: SimulationResult,
    delta_k: tuple[float, ...],
    *,
    pairwise: bool = True,
) -> IsfResult:
    """Get the ISF of an ensemble of trajectories, with its standard error.

    The pairwise ISF averages every pair of times of each trajectory with the
    same separation, which assumes the trajectory is stationary. Otherwise, the
    ISF is taken with respect to the position at the time closest to zero.
    """
    if pairwise:
        isf = _get_pairwise_isf(result.x_points, delta_k)
        times = result.times - result.times[0]
    else:
        origin_idx = np.argmin(np.abs(result.times)).item()
        isf = _get_origin_isf(result.x_points, delta_k, origin_idx=origin_idx)
        times = result.times - result.times[origin_idx]

    return IsfResult(
        times=times,
        isf=np.mean(isf, axis=0),
        error=np.std(isf, axis=0) / np.sqrt(isf.shape[0]),
        delta_k=delta_k,
        units=result.units,
    )


def get_mean_square(
    result: SimulationResult, *, direction: tuple[float, ...] | None = None
) -> RmsResult:
    """Get the mean square displacement <(x(t + tau) - x(t))^2> along a direction (by default the first axis) of an ensemble of trajectories, at each lag tau of its times, with its standard error.

    Each trajectory is averaged over every time origin t, which assumes it is
    stationary, by the sums over t of x(t)^2, of x(t + tau)^2 and of
    x(t) x(t + tau), the last by a fast Fourier transform: O(n log n) in the
    number of times n, rather than O(n^2). The lags near the length of the
    trajectory average few origins.
    """
    positions = np.asarray(result.x_points)
    unit = get_unit_vector_along_direction(positions.shape[1], direction)
    x = np.einsum("i,sit->st", unit, positions)
    n = x.shape[-1]
    remaining = np.arange(n, 0, -1)
    spectrum = np.fft.rfft(x, n=2 * n)
    product = np.fft.irfft(spectrum * spectrum.conj(), n=2 * n)[:, :n]
    squares = x**2
    # Sum over t of x(t)^2 and of x(t + tau)^2, for t + tau < n
    early = np.cumsum(squares, axis=-1)[:, ::-1]
    late = np.cumsum(squares[:, ::-1], axis=-1)[:, ::-1]
    per_trajectory = (early + late - 2 * product) / remaining
    return RmsResult(
        times=result.times - result.times[0],
        mean_square=per_trajectory.mean(axis=0),
        error=per_trajectory.std(axis=0) / np.sqrt(len(x)),
        direction=tuple(unit),
        units=result.units,
    )
