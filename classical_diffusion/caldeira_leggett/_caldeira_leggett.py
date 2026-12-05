# cspell: ignore rint Hermiticity polyfit
import contextlib
import dataclasses
import itertools
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np

from classical_diffusion._results import (
    RmsResult,
    SlowModes,
    check_mode_count,
    fold_times,
    get_unit_vector_along_direction,
)
from classical_diffusion.caldeira_leggett._bands import (
    Bands,
    get_bands,
    get_basis_map,
    get_edge_weight,
    get_energies,
    get_next_cutoff,
    get_shift_operator,
    get_shifted_momentum_index,
    get_velocity,
)
from classical_diffusion.caldeira_leggett._config import (
    DEFAULT_CONFIG,
    DEFAULT_EVOLUTION_CONFIG,
    CaldeiraLeggettConfig,
    EvolutionConfig,
)
from classical_diffusion.caldeira_leggett._evolution import (
    get_measurement,
    get_reduced_evolution,
)
from classical_diffusion.caldeira_leggett._linear import (
    EigenLiouvillian,
    get_eigen_liouvillian,
    to_eigen,
)
from classical_diffusion.caldeira_leggett._liouvillian import (
    Operators,
    get_kick_matrices,
    get_liouvillian,
    get_offset_operators,
    get_operators,
    get_twist_derivative,
)
from classical_diffusion.caldeira_leggett._model import Model, build_model
from classical_diffusion.caldeira_leggett._slow_modes import find_slow_modes
from classical_diffusion.caldeira_leggett._solver import (
    get_diffusion_coefficient,
    get_eigen,
    get_rms,
)
from classical_diffusion.caldeira_leggett._solver import (
    get_steady_state as get_band_steady_state,
)
from classical_diffusion.simulation import IsfResult
from classical_diffusion.util import cached, timed

if TYPE_CHECKING:

    from classical_diffusion.langevin._system import PeriodicSystem
    from classical_diffusion.simulation import TimeSpan


@dataclass(frozen=True, kw_only=True)
class SteadyState:
    """The steady state of the master equation of a periodic system, with the bands it is found in, and its diffusion constant along the first axis.

    The state is diagonal in the crystal momentum. The bands are only defined
    up to a phase, and up to a rotation where they are degenerate, which can
    differ each time they are found, so the state keeps its own.
    """

    bands: Bands
    density_matrix: np.ndarray[Any, np.dtype[np.complex128]]
    """The density matrix in the basis of the bands, (n_crystal_momenta, n_bands, n_bands)."""
    diffusion: float
    """D along the first axis (`get_diffusion_coefficient`), in the natural units."""
    error: float
    """The error of D from the basis, relative to D, measured by the change of D in larger bases (`_get_basis`)."""

    @property
    def model(self) -> Model:
        """The model of the bands."""
        return self.bands.model


def _get_steady_state_path(
    system: PeriodicSystem, *, config: CaldeiraLeggettConfig = DEFAULT_CONFIG
) -> Path:
    return Path(f"caldeira_leggett_steady_state_{hash(system)}_{hash(config)}.npz")


@cached(_get_steady_state_path, default_call="load_or_call_uncached")
@timed
def get_steady_state(
    system: PeriodicSystem, *, config: CaldeiraLeggettConfig = DEFAULT_CONFIG
) -> SteadyState:
    """Get the steady state of the master equation of a periodic system, in a basis of bands chosen to give D to config.basis_tol (`_get_basis`).

    Every ISF, and the diffusion constant, starts from the steady state. By
    default they load it from the cache, if it is there, but do not save it.
    Call ``get_steady_state.call_cached`` once, with the same configuration,
    to save it for them.
    """
    return _get_basis(system, config, None, None)


def _get_edge(
    bands: Bands, density_matrix: np.ndarray[Any, np.dtype[np.complex128]]
) -> tuple[float, float]:
    """Get the populations at the edge of the bands and of the plane waves.

    D is a small difference of terms of order D_free = k_B T / m gamma, each
    of which needs the bands above a state to complete it (the f-sum rule).
    The highest band has none, so its population leaves an error of about
    itself times D_free in D, as does the weight of each band on the
    outermost plane waves, which do not resolve it.
    """
    population = np.real(np.einsum("kaa->ka", density_matrix))
    top = abs(float(population[:, -1].sum()))
    return top, abs(float(np.sum(population * get_edge_weight(bands))))


def _get_growth(
    energies: np.ndarray[Any, np.dtype[np.float64]],
    population: np.ndarray[Any, np.dtype[np.float64]],
) -> float:
    """Get how far to raise the cutoff (k_B T) to lower the population of the highest band tenfold.

    The population falls about exponentially with the energy of the band,
    as exp(-E) in a Gibbs state, but more slowly where the friction mixes
    the bands: about exp(-0.44 E) for hydrogen on Cu(111). The rate is fitted
    over the bands within 10 k_B T of the highest. A raise aimed at the change
    of D per unit of population at the edge gave the same bases on 27 points
    in 1D and 2D.
    """
    lowest = energies.min(axis=0)
    weight = np.abs(population.sum(axis=0))
    near = (lowest > lowest[-1] - 10) & (weight > 0)
    rate = 1.0
    if np.count_nonzero(near) > 2:  # ruff:ignore[magic-value-comparison]
        rate = -float(np.polyfit(lowest[near], np.log(weight[near]), 1)[0])
    return max(np.log(10) / float(np.clip(rate, 0.5, 2.0)), 2.0)


def _solve_try(
    bands: Bands,
    direction: tuple[float, ...] | None,
    config: CaldeiraLeggettConfig,
    last: tuple[SteadyState, np.ndarray[Any, np.dtype[np.complex128]]] | None,
    density_matrix: np.ndarray[Any, np.dtype[np.complex128]] | None = None,
) -> tuple[SteadyState, np.ndarray[Any, np.dtype[np.complex128]]]:
    """Get the steady state (unless given) and D in the bands, and the response X_1 of D, from the steady state and response of the last try.

    The last try's steady state and response, projected onto these bands
    (X -> W X W^dagger, `get_basis_map`), are the initial guesses of the
    solves: the bands a raise adds hold little of either, so the solves only
    find the correction they make. For Li on Cu(111) in 2D it cut the
    applications of L of D from 2386 to 1427, and the time from 192 s to
    114 s; in 1D by 17-21%. There is no guess if the plane waves of the last
    try are not all in these bands' model.
    """
    operators, derivative, _ = _get_derivative(bands, direction)
    eigen = get_eigen(operators)
    overlap = None
    if last is not None:
        with contextlib.suppress(KeyError):
            overlap = get_basis_map(last[0].bands, bands)

    def guess(
        x: np.ndarray[Any, np.dtype[np.complex128]],
    ) -> np.ndarray[Any, np.dtype[np.complex128]] | None:
        if overlap is None:
            return None
        return overlap @ x @ overlap.conj().swapaxes(-1, -2)

    if density_matrix is None:
        density_matrix = get_band_steady_state(
            operators,
            eigen,
            bands.energies,
            config,
            None if last is None else guess(last[0].density_matrix),
        )
    diffusion, response = get_diffusion_coefficient(
        operators,
        eigen,
        derivative,
        density_matrix,
        config=config,
        initial_response=None if last is None else guess(last[1]),
    )
    state = SteadyState(
        bands=bands, density_matrix=density_matrix, diffusion=diffusion, error=np.inf
    )
    return state, response


def _get_raised_basis(
    state: SteadyState, energies: np.ndarray[Any, np.dtype[np.float64]]
) -> tuple[float, float]:
    """Get the (cutoff, plane wave factor) of the next try: the plane waves raised by 1.5 if they hold more of the population at the edge (`_get_edge`), and otherwise the cutoff (`_get_growth`)."""
    model = state.model
    top, plane_waves = _get_edge(state.bands, state.density_matrix)
    if plane_waves > top:
        return model.cutoff, 1.5 * model.plane_wave_factor
    population = np.real(np.einsum("kaa->ka", state.density_matrix))
    growth = _get_growth(state.bands.energies, population)
    return get_next_cutoff(model, energies, model.cutoff + growth), (
        model.plane_wave_factor
    )


def _get_basis(
    system: PeriodicSystem,
    config: CaldeiraLeggettConfig,
    direction: tuple[float, ...] | None,
    start: SteadyState | None,
) -> SteadyState:
    """Get the steady state in bands whose D along the direction (by default the first axis) the next two larger bases change by under a quarter of config.basis_tol.

    From a cutoff of 12 k_B T above the saddle and a plane wave factor of
    2.5 (or the basis of start), each try raises the basis
    (`_get_raised_basis`) and finds the steady state and D. Once each of the
    last two changes of D (relative to D) is below config.basis_tol / 4, the
    second to last basis is returned, with the sum of the two changes as its
    error (an estimate, not a bound). Two changes, not one, because a raise
    which adds only one of a pair of nearly degenerate bands leaves D nearly
    unchanged while its error is still large: on the DFT potential of
    hydrogen on Cu(111) D changes by about 1e-5 per raise in no clear order.
    The second to last basis, not the last, because the change to the last
    checks its error. Against a reference at a tolerance of 1e-6, on 27
    points in 1D and 2D, the largest error was 1.4e-5 at a tolerance of 1e-4.

    Raises
    ------
    RuntimeError
        If no basis is confirmed within 20 tries.
    """
    cutoff = 12.0 if start is None else start.model.cutoff
    factor = 2.5 if start is None else start.model.plane_wave_factor
    tries: list[SteadyState] = []
    last = None
    for _ in range(20):
        reused = start if not tries else None
        model = (
            build_model(system, config, cutoff=cutoff, plane_wave_factor=factor)
            if reused is None
            else reused.model
        )
        energies = get_energies(model)
        state, response = _solve_try(
            get_bands(model, energies) if reused is None else reused.bands,
            direction,
            config,
            last,
            None if reused is None else reused.density_matrix,
        )
        tries.append(state)
        last = (state, response)
        changes = [
            abs(b.diffusion - a.diffusion) / max(abs(state.diffusion), 1e-300)
            for a, b in itertools.pairwise(tries[-3:])
        ]
        if len(changes) == 2 and max(changes) <= config.basis_tol / 4:  # ruff:ignore[magic-value-comparison]
            return dataclasses.replace(tries[-2], error=sum(changes))
        cutoff, factor = _get_raised_basis(state, energies)
    msg = (
        f"No basis confirmed D to {config.basis_tol:.0e} within 20 tries:"
        " D did not converge, which it cannot if it is below the round off of"
        " the linear solves (linear_rtol D_free)"
    )
    raise RuntimeError(msg)


@dataclass(frozen=True, kw_only=True)
class _Sector:
    """The ISF at dK as Tr[O^dagger exp(L t) X_0], in the natural units of the model."""

    model: Model
    eigen: EigenLiouvillian
    """L, in its eigenvectors (`get_eigen_liouvillian`)."""
    initial: np.ndarray[Any, np.dtype[np.complex128]]
    """X_0."""
    observable: np.ndarray[Any, np.dtype[np.complex128]]
    """O."""
    delta_k: np.ndarray[Any, np.dtype[np.float64]]
    """dK, in the natural units."""
    steady_state: np.ndarray[Any, np.dtype[np.complex128]] | None
    """The steady state in the bands of the sector, if dK is on the reciprocal lattice: the sector is then that of dK = 0, whose Liouvillian preserves the trace."""


def _raise_cutoff(
    system: PeriodicSystem,
    config: CaldeiraLeggettConfig,
    model: Model,
    lost: float,
    last: tuple[float, float] | None,
) -> Model:
    """Get the model with the cutoff raised by as much as the loss of the ISF at t = 0 needs to fall to config.basis_tol, at the rate it fell from the last (cutoff, loss), or lost_rate."""
    # The rate (per k_B T of the cutoff) at which the part of rho e^{-i dK x} kicked above the highest band falls, before two cutoffs measure it.
    #
    # For hydrogen on Cu(111) in 1D at 2 |G| it falls as exp(-0.27 E).
    lost_rate = 0.25
    rate = lost_rate
    if last is not None and lost < last[1]:
        rate = np.log(last[1] / lost) / (model.cutoff - last[0])
    growth = np.log(lost / config.basis_tol) / float(np.clip(rate, 0.1, 1.0))
    return build_model(
        system,
        config,
        cutoff=get_next_cutoff(
            model, get_energies(model), model.cutoff + max(growth + 1, 2.0)
        ),
        plane_wave_factor=model.plane_wave_factor,
    )


def _get_sector(  # ruff:ignore[too-many-locals]
    system: PeriodicSystem,
    delta_k: tuple[float, ...],
    config: CaldeiraLeggettConfig,
) -> _Sector:
    """Get the sector of the ISF at dK, in bands raised until rho e^{-i dK x} loses at most config.basis_tol above the highest.

    The ISF at t = 0 is Tr[rho e^{-i dK x} e^{i dK x}] = 1, but in the bands
    e^{-i dK x} is truncated, and it loses the part of rho e^{-i dK x} kicked
    above the highest band, which is then the error of the whole ISF:
    for hydrogen on Cu(111) in 1D, in the bands of the steady state (to
    21 k_B T), 2e-6 at dK = |G| and 3e-3 at 2 |G|. Above the tolerance the
    cutoff is raised, by as much as the loss falls with it, and the steady
    state is projected onto the new bands, whose population above the
    old is negligible (`_get_basis`).

    Raises
    ------
    RuntimeError
        If the loss is not below the tolerance after 20 tries.
    """
    # The distance from a point of the grid of crystal momenta, in units of its spacing, below which dK is on it (`_get_sector`).
    on_grid = 1e-9
    state = get_steady_state.load_or_call_uncached(system, config=config)
    model, bands, density_matrix = state.model, state.bands, state.density_matrix
    # dK is split into the nearest point n @ cell_reciprocal_lattice_vectors and an offset
    # theta. Every operator shifts k by a multiple of cell_reciprocal_lattice_vectors, so k mod
    # cell_reciprocal_lattice_vectors is conserved, and rho e^{-i dK x} is in the sector of
    # crystal momentum transfer s = -n. The offset is removed by the gauge
    # transformation X -> X e^{i theta x}, after which the bra evolves under
    # the operators of the Bloch states on the offset grid,
    # e^{-i theta x} O e^{i theta x} (`get_offset_operators`). The ISF is then
    # Tr[e^{i (dK - theta) x} X(t)], so any dK is reached with the same cell.
    scaled = np.asarray(delta_k) / system.units.length_into(1.0, model.units)
    fraction = np.linalg.solve(model.cell_reciprocal_lattice_vectors.T, scaled)
    n = np.rint(fraction).astype(int)
    shift = tuple(-int(i) for i in n)
    # An offset of round off, as dK = |G| has in the natural units, is none,
    # so that the sector of dK on the grid is exactly that of its point
    offset = np.where(np.abs(fraction - n) < on_grid, 0.0, fraction - n) @ (
        model.cell_reciprocal_lattice_vectors
    )
    shifted_index = get_shifted_momentum_index(model, shift)
    last: tuple[float, float] | None = None
    for _ in range(20):
        # S[kappa] = <kappa - dK, m| e^{-i dK x} |kappa, n>, and the block
        # (kappa - dK, kappa) of rho e^{-i dK x} is rho[kappa - dK] S[kappa]
        scattering = get_shift_operator(bands, shift)
        initial = density_matrix[shifted_index] @ scattering
        lost = abs(1 - complex(np.sum(scattering.conj() * initial)))
        if lost <= config.basis_tol:
            break
        model, last = (
            _raise_cutoff(system, config, model, lost, last),
            (
                model.cutoff,
                lost,
            ),
        )
        bands = get_bands(model)
        overlap = get_basis_map(state.bands, bands)
        density_matrix = (
            overlap @ state.density_matrix @ overlap.conj().swapaxes(-1, -2)
        )
    else:
        msg = f"The bands did not hold rho e^(-i dK x) to {config.basis_tol:.0e}"
        raise RuntimeError(msg)
    kicks = get_kick_matrices(bands)
    operators = get_operators(bands.energies, kicks)
    bra = get_offset_operators(bands, kicks, offset)
    steady_state = None
    if np.all(offset == 0) and np.all(
        shifted_index == np.arange(model.n_crystal_momenta)
    ):
        steady_state = (
            state.density_matrix
            if model is state.model
            else get_band_steady_state(
                operators, get_eigen(operators), bands.energies, config
            )
        )
    return _Sector(
        model=model,
        eigen=get_eigen_liouvillian(get_liouvillian(operators, bra, shifted_index)),
        initial=initial,
        observable=scattering,
        delta_k=scaled,
        steady_state=steady_state,
    )


def _warn_friction(system: PeriodicSystem) -> None:
    """Warn if the friction is beyond max_friction, where the model error of the universal Lindblad equation is over 1%."""
    # The largest hbar gamma / k_B T at which the universal Lindblad equation is within 1% of the Caldeira-Leggett model.
    #
    # A Lindblad equation needs the bath to forget faster than the system relaxes
    # (the Born-Markov approximation): the correlation time of an Ohmic bath,
    # hbar / k_B T, short against the damping time 1 / gamma. The error is
    # measured on a free particle, whose diffusion constant in the Ohmic
    # Caldeira-Leggett model is k_B T / m gamma exactly at any temperature: the
    # universal Lindblad equation gives (k_B T / m gamma) (1 + (hbar gamma / 4 k_B T)^2),
    # to within the floor of 2e-4 of friction_tol = 1e-4, at hbar gamma / k_B T
    # from 0.1 to 2 (1.0027 at 0.2, 1.0101 at 0.4, 1.0158 at 0.5, 1.0626 at 1,
    # 1.2500 at 2), for the masses of H, Li and Na at 100-300 K, which give the
    # same ratio at the same hbar gamma / k_B T. The error passes 1% at 0.4.
    # Hydrogen on Cu(111) at 15 ps^-1 and 150 K is at 0.76, 3.6%.
    max_friction = 0.4
    ratio = float(system.gamma) * system.units.hbar / system.kbt
    if ratio > max_friction:
        msg = (
            f"hbar gamma / k_B T = {ratio:.2f} is above {max_friction}: the "
            "universal Lindblad equation is no longer Markovian, and overestimates "
            f"the diffusion constant of a free particle by {(ratio / 4) ** 2:.1%}"
        )
        # Reported at the caller of the public function, beyond its timer
        warnings.warn(msg, stacklevel=4)


@timed
def solve_isf(
    system: PeriodicSystem,
    delta_k: tuple[float, ...],
    time_span: TimeSpan,
    *,
    config: CaldeiraLeggettConfig = DEFAULT_CONFIG,
    evolution_config: EvolutionConfig = DEFAULT_EVOLUTION_CONFIG,
) -> IsfResult:
    """Solve the Caldeira-Leggett master equation of a periodic system, and get its ISF.

    The ISF I(delta_k, t) = Tr[e^{i delta_k x} V(t) (rho e^{-i delta_k x})]
    of the steady state rho is found at every time to evolution_config.stop, by
    two-sided Lanczos (Pade via Lanczos, `get_reduced_evolution`). The
    solver is deterministic, so the ISF has no statistical error.

    At negative times the ISF of the steady state is, by the quantum
    regression theorem, I(-t) = <e^{-i delta_k x(t)} e^{i delta_k x(0)}> =
    Tr[e^{-i delta_k x} V(t) (e^{i delta_k x} rho)], and as V(t) preserves
    Hermiticity (the master equation is of Lindblad form), this is I(t)^*,
    as it is for the exact stationary correlation. Evolved explicitly for
    hydrogen on Cu(111) in 1D at 0.1, 0.3 and 1 |G|, it equals I(t)^* to
    7.6e-12, 2.1e-11 and 4.7e-9, the tolerance of the evolution, where the
    ISF has |Im I| up to 3.9e-4. The other order of the operators,
    Tr[e^{-i delta_k x} V(t) (rho e^{i delta_k x})], is I(-delta_k, t), which
    differs from I(t)^* by up to 7.8e-4.

    The bands are raised until they hold rho e^{-i delta_k x} to
    config.basis_tol (`_get_sector`), so any delta_k is reached. The Lindblad
    operators couple to e^{+-i q x} in place of x, which keeps the equation
    periodic, with the spectral function of the universal
    Lindblad equation as the temperature correction, so that the steady state
    is close to the Gibbs state at any temperature.

    Parameters
    ----------
    system
        The periodic system. Its friction is isotropic.
    delta_k
        The scattering wavevector, in the units of the system.
    time_span
        The times of the ISF, in the units of the system, from any t_start
        (the ISF at t < 0 is the conjugate of that at |t|).
    config
        The basis and linear solves, see `CaldeiraLeggettConfig`.
    evolution_config
        The convergence of the evolution, see `EvolutionConfig`.

    Raises
    ------
    ValueError
        If the times are not a one dimensional array of finite numbers.

    Warns
    -----
    UserWarning
        If hbar gamma / k_B T > 0.4, where the universal Lindblad equation
        overestimates D of a free particle by over 1% (`_warn_friction`).
    """  # ruff:ignore[docstring-extraneous-exception]
    magnitudes, unfold = fold_times(time_span.times)
    _warn_friction(system)
    sector = _get_sector(system, delta_k, config)
    # Tr[O^dagger X(t)] by two-sided Lanczos, less the steady state where
    # the Liouvillian preserves the trace (`get_reduced_evolution`)
    evolution = get_reduced_evolution(
        sector.eigen,
        jnp.asarray(sector.initial),
        jnp.asarray(sector.observable),
        system.units.time_into(magnitudes, sector.model.units),
        config=evolution_config,
        steady_state=None
        if sector.steady_state is None
        else jnp.asarray(sector.steady_state),
    )
    # The ISF at exactly the given times, rather than at their round trip
    # through the natural units
    return IsfResult(
        times=time_span.times,
        isf=unfold(evolution.values, hermitian=True),
        delta_k=delta_k,
        units=system.units,
    )


@timed
def get_slow_modes(
    system: PeriodicSystem,
    delta_k: tuple[float, ...],
    n_modes: int = 1,
    *,
    config: CaldeiraLeggettConfig = DEFAULT_CONFIG,
    evolution_config: EvolutionConfig = DEFAULT_EVOLUTION_CONFIG,
) -> SlowModes:
    """Get the slowest modes of the ISF of a periodic system at dK, by Jacobi-Davidson (`find_slow_modes`).

    The modes are the eigenvalues lambda_j of the Liouvillian, with
    the weights a_j of each in the ISF, so that
    I(t) = sum_j a_j exp(lambda_j t) once the faster modes have decayed
    (`get_long_time_isf`). Modes the ISF does not see are skipped. It needs
    no time steps: for lithium on Cu(110) in 2D, 600-700 applications of L,
    3 times fewer than a matrix pencil fit to 10 / friction of the ISF,
    which also misfits the hopping rate at large dK. The slow modes are
    also poles of the two-sided Lanczos recurrence of `solve_isf`, where
    their rates converge to 1e-8 early, but certifying each eigenvector to
    evolution_config.mode_rtol from the recurrence took 2.6-7 times the
    applications of L of Jacobi-Davidson for H and Li on Cu(111) in 1D, and
    13-17 times for Na.

    Parameters
    ----------
    system
        The periodic system. Its friction is isotropic.
    delta_k
        The scattering wavevector, in the units of the system.
    n_modes
        The number of modes, slowest first: by default the slowest. At dK = 0 the only mode seen is the
        steady state, so fewer are found.
    config
        The basis and linear solves, see `CaldeiraLeggettConfig`.
    evolution_config
        The convergence of the modes, see `EvolutionConfig`.

    Raises
    ------
    ValueError
        If n_modes is negative.

    Warns
    -----
    UserWarning
        If hbar gamma / k_B T > 0.4, where the universal Lindblad equation
        overestimates D of a free particle by over 1% (`_warn_friction`).
    """  # ruff:ignore[docstring-extraneous-exception]
    check_mode_count(n_modes)
    _warn_friction(system)
    sector = _get_sector(system, delta_k, config)
    # A rate in the natural units, over the natural unit of time in the system's
    natural = sector.model.units.time_into(1.0, system.units)
    if n_modes == 0:
        return SlowModes(
            system=system,
            delta_k=tuple(delta_k),
            rates=np.zeros(0, complex),
            amplitudes=np.zeros(0, complex),
        )
    eigen = sector.eigen
    start = to_eigen(eigen, jnp.asarray(sector.initial))
    measurement = get_measurement(eigen, jnp.asarray(sector.observable))
    modes, _ = find_slow_modes(
        eigen,
        start,
        measurement,
        n_modes,
        config=evolution_config,
    )
    return SlowModes(
        system=system,
        delta_k=tuple(delta_k),
        rates=np.array([m.rate for m in modes], dtype=complex) / natural,
        amplitudes=np.array([m.amplitude for m in modes], dtype=complex),
    )


@timed
def get_diffusion_constant(
    system: PeriodicSystem,
    *,
    direction: tuple[float, ...] | None = None,
    config: CaldeiraLeggettConfig = DEFAULT_CONFIG,
) -> float:
    """Get the diffusion constant of a periodic system under the Caldeira-Leggett master equation.

    The diffusion constant D along a direction is the limit of the dephasing
    rate of the ISF over delta_k^2 as delta_k -> 0. It is found exactly from
    perturbation theory in delta_k about the steady state, with one linear
    solve, rather than from an ISF, which decays ever more slowly as
    delta_k -> 0. Along the first axis it is found with the steady state,
    which checks the basis by it (`_get_basis`), so it costs nothing more.

    Parameters
    ----------
    system
        The periodic system. Its friction is isotropic.
    direction
        The direction along which to find D, by default the first axis.
    config
        The basis and linear solves, see `CaldeiraLeggettConfig`.

    Returns
    -------
    float
        The diffusion constant, in the units of the system.

    Warns
    -----
    UserWarning
        If hbar gamma / k_B T > 0.4, where the universal Lindblad equation
        overestimates D of a free particle by over 1% (`_warn_friction`).
    """
    _warn_friction(system)
    state = _get_state(system, config, direction)
    model = state.model
    # D has units of length^2 / time
    length = model.units.length_into(1.0, system.units)
    return state.diffusion * length**2 / model.units.time_into(1.0, system.units)


def _get_state(
    system: PeriodicSystem,
    config: CaldeiraLeggettConfig,
    direction: tuple[float, ...] | None,
) -> SteadyState:
    """Get the steady state with D along the direction, in bands which give that D to config.basis_tol.

    The steady state finds them along the first axis. Along another, D can
    be far smaller (across the rows of an fcc(110) surface), so it is
    checked by a larger basis again, from the bands of the steady state
    (`_get_basis`).
    """
    state = get_steady_state.load_or_call_uncached(system, config=config)
    unit = np.eye(state.model.n_dim)[0]
    if direction is None or np.allclose(
        np.asarray(direction) / np.linalg.norm(direction), unit
    ):
        return state
    return _get_basis(system, config, direction, state)


def _get_derivative(
    bands: Bands,
    direction: tuple[float, ...] | None,
) -> tuple[Operators, Operators, np.ndarray[Any, np.dtype[np.float64]]]:
    """Get the operators, their twist derivative along the direction (by default the first axis), and its unit vector."""
    model = bands.model
    unit = get_unit_vector_along_direction(model.n_dim, direction)
    operators, derivative = get_twist_derivative(
        bands.energies,
        get_kick_matrices(bands),
        get_velocity(bands, unit),
    )
    return operators, derivative, unit


@timed
def solve_rms(
    system: PeriodicSystem,
    time_span: TimeSpan,
    *,
    direction: tuple[float, ...] | None = None,
    config: CaldeiraLeggettConfig = DEFAULT_CONFIG,
    evolution_config: EvolutionConfig = DEFAULT_EVOLUTION_CONFIG,
) -> RmsResult:
    """Solve the Caldeira-Leggett master equation of a periodic system, and get its mean square displacement along a direction.

    The mean square displacement <(x(t) - x(0))^2> is the limit dK -> 0 of
    -2 ln I(dK, t) / dK^2, the width of the Gaussian <e^{i dK x}> =
    e^{i dK <x>} e^{-dK^2 <dx^2> / 2}, but it is found exactly, from the
    second derivative of the ISF at dK = 0, so it is that of the infinite
    surface with no bias from a finite dK (`get_rms`). Its slope at long
    times is 2 D (`get_diffusion_constant`). It costs a linear solve and
    two linear solves and one evolution.

    Parameters
    ----------
    system
        The periodic system. Its friction is isotropic.
    time_span
        The times, in the units of the system, from any t_start (the mean
        square displacement is even in t).
    direction
        The direction along which x is measured, by default the first axis.
    config
        The basis and linear solves, see `CaldeiraLeggettConfig`.
    evolution_config
        The convergence of the evolution, see `EvolutionConfig`.

    Raises
    ------
    ValueError
        If the times are not a one dimensional array of finite numbers.

    Warns
    -----
    UserWarning
        If hbar gamma / k_B T > 0.4, where the universal Lindblad equation
        overestimates D of a free particle by over 1% (`_warn_friction`).
    """  # ruff:ignore[docstring-extraneous-exception]
    magnitudes, unfold = fold_times(time_span.times)
    _warn_friction(system)
    state = _get_state(system, config, direction)
    model, bands, rho = state.model, state.bands, state.density_matrix
    operators, derivative, unit = _get_derivative(bands, direction)
    result = get_rms(
        operators,
        get_eigen(operators),
        derivative,
        rho,
        system.units.time_into(magnitudes, model.units),
        direction=tuple(unit),
        units=model.units,
        config=config,
        evolution_config=evolution_config,
    )
    length = model.units.length_into(1.0, system.units)
    return RmsResult(
        times=time_span.times,
        # Even in t, as <(x(-t) - x(0))^2> = <(x(0) - x(t))^2> in the steady state
        mean_square=unfold(result.mean_square) * length**2,
        direction=tuple(unit),
        units=system.units,
    )
