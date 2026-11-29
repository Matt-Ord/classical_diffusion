# cspell: ignore Golub Kahan bidiagonalization btol lsqr reorthogonalization tocsr unconverged vdot
"""The overdamped limit of the Langevin equation, the Smoluchowski equation, solved by Golub-Kahan bidiagonalization of A_+, with -L = D_0 A_+^dag A_+ its symmetrised generator."""

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

from classical_diffusion._results import (
    RmsResult,
    SlowModes,
    fold_times,
    get_mode_selection,
    get_unit_vector_along_direction,
    select_modes,
)
from classical_diffusion.kramers._config import DEFAULT_CONFIG, KramersConfig
from classical_diffusion.kramers._krylov import KrylovProblem, get_modal_sum
from classical_diffusion.kramers._model import (
    Model,
    build_model,
    get_plane_waves,
    get_plane_waves_within,
    get_rows,
)
from classical_diffusion.kramers._smoluchowski import (
    get_amplitude,
    get_extended_vectors,
    get_gradient_operator,
    get_grid_size,
)
from classical_diffusion.simulation import IsfResult
from classical_diffusion.util import timed

if TYPE_CHECKING:
    from collections.abc import Callable

    from classical_diffusion._modal import ModalSum
    from classical_diffusion.langevin._system import PeriodicSystem
    from classical_diffusion.simulation import TimeSpan


class _Generator:
    """-L = D_0 A_+^dag A_+ at K, with A_+ on the plane waves as one sparse operator (its components stacked), and the equilibrium amplitude w."""

    def __init__(
        self,
        model: Model,
        vectors: np.ndarray[Any, np.dtype[np.int64]],
        delta_k: np.ndarray[Any, np.dtype[np.float64]],
    ) -> None:
        dense = get_gradient_operator(model, vectors, delta_k)
        self.gradient = scipy.sparse.csr_array(dense.reshape(-1, len(vectors)))
        self.adjoint = self.gradient.conj().T.tocsr()
        self.diffusion = 1 / model.friction
        self.vectors = vectors
        self.model = model
        self.amplitude = get_amplitude(model, vectors, get_grid_size(vectors))
        self.norm = float(np.vdot(self.amplitude, self.amplitude).real)

    def get_modes(
        self,
        start: np.ndarray[Any, np.dtype[np.complex128]],
        times: np.ndarray[Any, np.dtype[np.float64]],
        *,
        error: Callable[[ModalSum, ModalSum], float],
        tol: float,
        deflate: bool = False,
    ) -> ModalSum:
        """Get <u| e^{L t} |u> / <w|w> as a modal sum, by Golub-Kahan bidiagonalization of A_+ (`get_modal_sum`), on the complement of w (the null vector at K = 0) if deflated.

        The rates are D_0 times the squared singular values of A_+ in the
        Krylov space, so a slow rate keeps its relative accuracy however far
        below the fastest: the hop over a barrier of 30 k_B T, 1e-15 of the
        fastest rate in the plane waves, to 1e-8.
        """
        w = self.amplitude / np.sqrt(self.norm)

        def project(
            v: np.ndarray[Any, np.dtype[np.complex128]],
        ) -> np.ndarray[Any, np.dtype[np.complex128]]:
            return v - w * np.vdot(w, v) if deflate else v

        modal = get_modal_sum(
            KrylovProblem(
                operator=(
                    lambda v: self.gradient @ project(v),
                    lambda u: project(self.adjoint @ u),
                ),
                parity=None,
                rates_of=lambda mu: -self.diffusion * mu,
                span=float(times[-1]),
                error=error,
                tolerance=tol,
                block=_BLOCK,
            ),
            start,
        )
        return dataclasses.replace(modal, residues=modal.residues / self.norm)

    def force_amplitude(
        self, direction: np.ndarray[Any, np.dtype[np.float64]]
    ) -> np.ndarray[Any, np.dtype[np.complex128]]:
        """(e . grad V) w = -2 e . grad w, in the plane waves."""
        k = self.vectors @ self.model.reciprocal_lattice_vectors @ direction
        return -2j * k * self.amplitude


def scaled_delta_k(
    system: PeriodicSystem, model: Model, delta_k: tuple[float, ...]
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Get dK in the natural units of the model."""
    return np.asarray(delta_k, dtype=float) / system.units.length_into(1.0, model.units)


_BLOCK = 8
"""The Golub-Kahan steps between evaluations of the modal sum."""
WEIGHT_FLOOR = 1e-12
"""The weight in the ISF below which a mode is not reported."""


def get_slow_window_modes(
    modes_over: Callable[[float], ModalSum], window: float
) -> ModalSum:
    """Get the modes of an ISF converged over a window which extends to 20 times the slowest decay time seen in it.

    The ISF to tol over a window fixes a rate only to about
    tol / (weight window), so a hop far slower than the first window (a
    barrier of 16 k_B T: 3e-3 relative over 20 / gamma) is resolved only
    once the window grows to its own decay time. Modes of weight below
    WEIGHT_FLOOR, which are not reported, do not set the window.

    Raises
    ------
    RuntimeError
        If the window still grows after max_windows windows.
    """
    max_windows = 6
    # The decay times of the slowest mode seen over which its window extends (`get_slow_window_modes`).
    window_decays = 20.0
    for _ in range(max_windows):
        modes = modes_over(window)
        rates, weights = modes.kept
        decaying = rates.real[(rates.real < 0) & (np.abs(weights) > WEIGHT_FLOOR)]
        slowest = window_decays / -decaying.max() if len(decaying) else window
        if slowest <= 1.5 * window:
            return modes
        window = slowest
    msg = f"The slow modes did not converge within {max_windows} windows"
    raise RuntimeError(msg)


_GROW = 1.3


def _converge_radius[R](
    model: Model,
    config: KramersConfig,
    compute: Callable[[np.ndarray[Any, np.dtype[np.int64]]], R],
    change: Callable[[R, R], float],
) -> R:
    """Grow the radius of the plane waves by 1.3, from those which hold e^{-V / 2} to config.amplitude_tol, until the result changes by less than config.tol / 3, and get the result in the larger.

    The check is on the result itself, so whatever the first radius, the
    result is not returned unconverged.

    Raises
    ------
    RuntimeError
        If the result does not converge within max_rounds.
    """
    max_rounds = 12
    vectors = get_plane_waves(model, config.amplitude_tol)
    radius = max(
        float(
            np.max(np.linalg.norm(vectors @ model.reciprocal_lattice_vectors, axis=-1))
        ),
        1.0,
    )
    previous = compute(get_plane_waves_within(model, radius))
    for _ in range(max_rounds):
        radius *= _GROW
        current = compute(get_plane_waves_within(model, radius))
        if change(previous, current) < config.tol / 3:
            return current
        previous = current
    msg = (
        "The overdamped limit did not converge in the plane waves: e^{-V / 2}"
        " varies over too many orders of magnitude for them to hold it at the saddle"
    )
    raise RuntimeError(msg)


def _get_isf_modes(
    system: PeriodicSystem,
    delta_k: tuple[float, ...],
    times: np.ndarray[Any, np.dtype[np.float64]],
    config: KramersConfig,
) -> ModalSum:
    """Get the ISF as a modal sum, converged until it changes by less than config.tol / 10 at the times, in plane waves which change it by less than config.tol / 3 (`_converge_radius`)."""
    model = build_model(system)
    scaled = scaled_delta_k(system, model, delta_k)

    def compute(vectors: np.ndarray[Any, np.dtype[np.int64]]) -> ModalSum:
        generator = _Generator(model, vectors, scaled)
        return generator.get_modes(
            generator.amplitude,
            times,
            error=lambda a, b: (
                float(np.max(np.abs(a.values(times) - b.values(times))))
                / generator.norm
            ),
            tol=0.1 * config.tol,
        )

    return _converge_radius(
        model,
        config,
        compute,
        lambda a, b: float(np.max(np.abs(a.values(times) - b.values(times)))),
    )


@timed
def solve_isf_overdamped(
    system: PeriodicSystem,
    delta_k: tuple[float, ...],
    time_span: TimeSpan,
    *,
    config: KramersConfig = DEFAULT_CONFIG,
) -> IsfResult:
    """Get the ISF of a periodic system in the overdamped limit of the Langevin equation, the Smoluchowski equation.

    The position diffuses with D_0 = k_B T / (m gamma) in the force of the
    potential. In the symmetrised frame, where a density is e^{-V / 2} times
    its amplitude, the generator at K is -D_0 A^dag A, with
    A = grad - i K + grad V / 2, Hermitian, so the ISF
    I(K, t) = <w| e^{L t} |w> / <w|w>, w = e^{-V / 2}, is a sum of decaying
    exponentials. Their rates and weights are the Gauss quadrature of the
    spectral measure of -L in w, by Golub-Kahan bidiagonalization of A
    (`get_modal_sum`), extended until the ISF at the times changes by less
    than config.tol / 10 over two blocks of steps.

    Parameters
    ----------
    system
        The periodic system.
    delta_k
        The scattering wavevector, in the units of the system.
    time_span
        The times of the ISF, in the units of the system, from any t_start
        (the ISF at t < 0 is the conjugate of that at |t|).
    config
        The convergence, see `KramersConfig`.

    Raises
    ------
    ValueError
        If the times are not a one dimensional array of finite numbers.
    """  # ruff:ignore[docstring-extraneous-exception]
    magnitudes, unfold = fold_times(time_span.times)
    model = build_model(system)
    natural = system.units.time_into(magnitudes, model.units)
    isf = _get_isf_modes(system, delta_k, natural, config).values(natural).real
    return IsfResult(
        times=time_span.times,
        isf=unfold(isf, hermitian=True),
        delta_k=delta_k,
        units=system.units,
    )


@timed
def get_slow_modes_overdamped(
    system: PeriodicSystem,
    delta_k: tuple[float, ...],
    n_modes: int | None = None,
    *,
    config: KramersConfig = DEFAULT_CONFIG,
) -> SlowModes:
    """Get the slowest modes of the overdamped ISF of a periodic system at dK, I(t) = sum_j a_j exp(lambda_j t).

    The modes are those of `solve_isf_overdamped`, converged at the times
    0 to 100 / (D_0 |G|^2) of the shortest reciprocal vector G, or to 20
    times the slowest decay time seen, where that is longer
    (`get_slow_window_modes`).

    Parameters
    ----------
    system
        The periodic system.
    delta_k
        The scattering wavevector, in the units of the system.
    n_modes
        The number of modes, by default every mode slower than a quarter of
        the friction, and at least one.
    config
        The convergence, see `KramersConfig`.

    Raises
    ------
    ValueError
        If n_modes is negative.
    """  # ruff:ignore[docstring-extraneous-exception]
    model = build_model(system)
    selection = get_mode_selection(n_modes, model.friction)
    g = float(np.min(np.linalg.norm(model.reciprocal_lattice_vectors, axis=-1)))
    modes = get_slow_window_modes(
        lambda span: _get_isf_modes(system, delta_k, np.linspace(0, span, 400), config),
        100 * model.friction / g**2,
    )
    rates, weights = modes.kept
    seen = np.abs(weights) > WEIGHT_FLOOR
    rates, amplitudes = select_modes(rates[seen], weights[seen], selection)
    natural = model.units.time_into(1.0, system.units)
    return SlowModes(
        system=system,
        delta_k=tuple(delta_k),
        rates=rates / natural,
        amplitudes=amplitudes,
    )


@timed
def get_diffusion_constant_overdamped(
    system: PeriodicSystem,
    *,
    direction: tuple[float, ...] | None = None,
    config: KramersConfig = DEFAULT_CONFIG,
) -> float:
    """Get the diffusion constant of a periodic system in the overdamped limit of the Langevin equation.

    D = D_0 - D_0^2 int_0^inf <F(t) F(0)> dt / (k_B T)^2 along the direction e,
    F = e . grad V, found as a least squares residual, a sum of squares, so
    that it is accurate relative to itself however far below D_0
    (`_get_diffusion_ratio`).

    Parameters
    ----------
    system
        The periodic system.
    direction
        The direction along which to find D, by default the first axis.
    config
        The convergence, see `KramersConfig`.

    Returns
    -------
    float
        The diffusion constant, in the units of the system.
    """
    model = build_model(system)
    ratio = _get_diffusion_ratio(
        model, get_unit_vector_along_direction(model.n_dim, direction), config
    )
    length = model.units.length_into(1.0, system.units)
    return (
        ratio * length**2 / (model.friction * model.units.time_into(1.0, system.units))
    )


def _get_diffusion_ratio(
    model: Model, unit: np.ndarray[Any, np.dtype[np.float64]], config: KramersConfig
) -> float:
    """Get D / D_0 = min_u |e w - A u|^2 / <w|w>, with A = grad + grad V / 2 at K = 0, growing the plane waves until it converges.

    D = D_0 - D_0^2 <F w| (-L)^{-1} |F w> / <w|w> with F w = A^dag (e w),
    and -L = D_0 A^dag A, so D / D_0 is the norm of the part of e w outside
    the range of A, over <w|w>: the least squares residual, a sum of
    squares. It is accurate relative to itself even for deep barriers,
    where D is many orders below D_0 and the difference of the two terms
    would be lost to round off: for lithium across the rows of Cu(110),
    D = 5.9e-15 D_0. The least squares problem is solved by LSQR, and the
    residual e w - A u formed explicitly, in plane waves which change D by
    less than config.tol / 3 of itself (`_converge_radius`).

    Raises
    ------
    RuntimeError
        If D does not converge in the plane waves.
    """  # ruff:ignore[docstring-extraneous-exception]
    # The relative residual of the normal equations at which LSQR stops (`_get_diffusion_ratio`): the error of the least squares residual is quadratic in that of the solution.
    lsqr_tol = 1e-10

    def compute(vectors: np.ndarray[Any, np.dtype[np.int64]]) -> float:
        gradient = get_gradient_operator(model, vectors, np.zeros(model.n_dim))
        w = get_amplitude(model, vectors, get_grid_size(vectors))
        # e w, on the rows of the gradient: the inputs come first in its
        # output plane waves only up to their order, so place it by index
        extended = get_extended_vectors(model, vectors)
        index = {tuple(int(i) for i in v): k for k, v in enumerate(get_rows(extended))}
        rows = np.array([index[tuple(int(i) for i in v)] for v in get_rows(vectors)])
        field = np.zeros((model.n_dim, len(extended)), dtype=np.complex128)
        field[:, rows] = unit[:, None] * w[None, :]
        field = field.reshape(-1)
        stacked = scipy.sparse.csr_array(gradient.reshape(-1, len(vectors)))
        solution = scipy.sparse.linalg.lsqr(
            stacked,
            field,
            atol=lsqr_tol,
            btol=lsqr_tol,
            conlim=0,
            iter_lim=20 * len(vectors),
        )[0]
        residual = float(np.sum(np.abs(field - stacked @ solution) ** 2))
        return residual / float(np.vdot(w, w).real)

    return _converge_radius(model, config, compute, lambda a, b: abs(a - b) / abs(b))


def _mean_square(
    modes: ModalSum,
    d0: float,
    diffusion: float,
    times: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """2 D t + 2 D_0^2 sum_j w_j (1 - e^{-l_j t}) / l_j^2, for the modes of the force correlation, w_j e^{-l_j t}.

    This is 2 D_0 t - 2 D_0^2 sum_j w_j [t / l_j - (1 - e^{-l_j t}) / l_j^2]
    with D = D_0 - D_0^2 sum_j w_j / l_j, written as a sum of positive terms.
    A pole at l_j = 0 is the null vector w of -L, which the start does not
    hold, seen through round off.
    """
    rates, residues = modes.kept
    nodes = -rates.real
    keep = nodes > 0
    nodes, weights = nodes[keep], residues[keep].real
    memory = (-np.expm1(-nodes * times[:, None])) / nodes**2
    return 2 * diffusion * times + 2 * d0**2 * (memory @ weights)


@timed
def solve_rms_overdamped(
    system: PeriodicSystem,
    time_span: TimeSpan,
    *,
    direction: tuple[float, ...] | None = None,
    config: KramersConfig = DEFAULT_CONFIG,
) -> RmsResult:
    """Get the mean square displacement of a periodic system along a direction, in the overdamped limit of the Langevin equation.

    <(x(t) - x(0))^2> = 2 D_0 t - 2 D_0^2 int_0^t (t - u) <F(u) F(0)> du,
    with the force correlation <F w| e^{L t} |F w> / <w|w> at K = 0 as a
    modal sum (`get_modal_sum`, on -L deflated of its null vector w), which
    is 2 D t + 2 D_0^2 sum_j w_j (1 - e^{-l_j t}) / l_j^2 in its rates l_j
    and weights w_j, with D from `get_diffusion_constant_overdamped`: a sum
    of positive terms, accurate however far D is below D_0. The modal sum is
    extended until the mean square displacement at the times changes by less
    than config.tol / 10 of itself over two blocks of steps.

    Parameters
    ----------
    system
        The periodic system.
    time_span
        The times, in the units of the system, from any t_start (the mean
        square displacement is even in t).
    direction
        The direction along which x is measured, by default the first axis.
    config
        The convergence, see `KramersConfig`.

    Raises
    ------
    ValueError
        If the times are not a one dimensional array of finite numbers.
    """  # ruff:ignore[docstring-extraneous-exception]
    magnitudes, unfold = fold_times(time_span.times)
    model = build_model(system)
    natural = system.units.time_into(magnitudes, model.units)
    unit = get_unit_vector_along_direction(model.n_dim, direction)
    length = model.units.length_into(1.0, system.units)
    d0 = 1 / model.friction
    diffusion = d0 * _get_diffusion_ratio(model, unit, config)
    if len(natural) == 1:
        # Only t = 0
        mean_square = 2 * diffusion * natural
    else:

        def relative(
            a: np.ndarray[Any, np.dtype[np.float64]],
            b: np.ndarray[Any, np.dtype[np.float64]],
        ) -> float:
            return float(np.max(np.abs(a - b)[1:] / np.abs(b[1:])))

        def compute(
            vectors: np.ndarray[Any, np.dtype[np.int64]],
        ) -> np.ndarray[Any, np.dtype[np.float64]]:
            generator = _Generator(model, vectors, np.zeros(model.n_dim))
            force = generator.force_amplitude(unit)
            w = generator.amplitude / np.sqrt(generator.norm)
            force -= w * np.vdot(w, force)

            def scaled(m: ModalSum) -> ModalSum:
                return dataclasses.replace(m, residues=m.residues / generator.norm)

            modes = generator.get_modes(
                force,
                natural,
                error=lambda a, b: relative(
                    _mean_square(scaled(a), d0, diffusion, natural),
                    _mean_square(scaled(b), d0, diffusion, natural),
                ),
                tol=0.1 * config.tol,
                deflate=True,
            )
            return _mean_square(modes, d0, diffusion, natural)

        mean_square = _converge_radius(model, config, compute, relative)
    return RmsResult(
        times=time_span.times,
        mean_square=unfold(mean_square) * length**2,
        direction=tuple(unit),
        units=system.units,
    )
