# cspell: ignore eigvalsh triu
import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from classical_diffusion._periodic import (
    get_potential_terms,
    get_reciprocal_lattice_vectors,
    get_saddle_energy,
    get_vectors_within,
)
from classical_diffusion.system import unit_with_trajectory_scale

if TYPE_CHECKING:
    from classical_diffusion._periodic import Terms
    from classical_diffusion.caldeira_leggett._config import CaldeiraLeggettConfig
    from classical_diffusion.langevin._system import PeriodicSystem
    from classical_diffusion.system import UnitSystem


@dataclass(frozen=True, kw_only=True, eq=False)
class Model:
    """A periodic Caldeira-Leggett model, in natural units.

    The units are those in which hbar = m = k_B T = 1. The unit of length is
    then the coherence length of a free particle, hbar / sqrt(m k_B T): its
    thermal state has the coherence <x + s| rho |x> ~ e^{-s^2 / 2}.

    The simulation cell holds n_periods periods of the potential along each
    lattice vector, so its crystal momenta are the integer vectors kappa of
    the reciprocal lattice of the cell, modulo n_periods. Every crystal
    momentum has the plane waves k = kappa @ cell_reciprocal_lattice_vectors + G @ reciprocal,
    for the same reciprocal lattice vectors G of the potential, in the same
    order.
    """

    system: PeriodicSystem
    """The system in the natural units, in which hbar = m = k_B T = 1."""
    n_periods: int
    friction_directions: Terms
    """The direction c and weight w of each pair of Lindblad operators e^{+-i q x}, q = c @ cell_reciprocal_lattice_vectors."""
    plane_wave_vectors: np.ndarray[Any, np.dtype[np.int64]]
    """The reciprocal lattice vectors G of the potential in the plane wave basis, (n_plane_waves, n_dim)."""
    saddle_energy: float
    """The energy at which the classically allowed region first connects a site to its periodic images (`get_saddle_energy`)."""
    cutoff: float
    """Every band whose lowest energy is within this (k_B T) of the saddle, or the ground state if it is higher, is kept (`get_bands`)."""
    plane_wave_factor: float
    """The plane waves reach this times the kinetic energy that a particle at the cutoff can have, its height above the minimum of the potential."""

    @property
    def units(self) -> UnitSystem:
        """The natural units, in which hbar = m = k_B T = 1."""
        return self.system.units

    @property
    def friction(self) -> float:
        """The friction, in the natural units."""
        return float(self.system.gamma)

    @functools.cached_property
    def potential(self) -> Terms:
        """The Fourier components V_G of the potential, without its constant, for G = c @ reciprocal_lattice_vectors."""
        return get_potential_terms(self.system)

    @property
    def cell_reciprocal_lattice_vectors(self) -> np.ndarray[Any, np.dtype[np.float64]]:
        """The primitive reciprocal lattice vectors of the simulation cell, as rows."""
        return self.reciprocal_lattice_vectors / self.n_periods

    @property
    def n_dim(self) -> int:
        """The number of spatial dimensions."""
        return self.system.n_dim

    @property
    def n_crystal_momenta(self) -> int:
        """The number of crystal momenta of the cell."""
        return self.n_periods**self.n_dim

    @property
    def reciprocal_lattice_vectors(self) -> np.ndarray[Any, np.dtype[np.float64]]:
        """The primitive reciprocal lattice vectors of the potential, as rows."""
        return get_reciprocal_lattice_vectors(self.system, 1.0)

    @property
    def crystal_momenta(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        """The crystal momenta, (n_crystal_momenta, n_dim) (`_get_crystal_momenta`)."""
        return _get_crystal_momenta(self.n_periods, self.n_dim)


def _get_crystal_momenta(
    n_periods: int, n_dim: int
) -> np.ndarray[Any, np.dtype[np.int64]]:
    """Get the crystal momenta of a cell of n_periods along each axis, (n_crystal_momenta, n_dim), each in the range closest to zero.

    They are in the order of their flat index, the C order of kappa mod n_periods.
    """
    index = np.unravel_index(np.arange(n_periods**n_dim), (n_periods,) * n_dim)
    return np.mod(np.stack(index, axis=-1) + n_periods // 2, n_periods) - n_periods // 2


def get_plane_wave_potential(
    plane_wave_vectors: np.ndarray[Any, np.dtype[np.int64]], potential: Terms
) -> np.ndarray[Any, np.dtype[np.complex128]]:
    """Get the potential in the plane waves, (n_plane_waves, n_plane_waves).

    It couples plane waves which differ by a reciprocal lattice vector, so
    it is the same at every crystal momentum.
    """
    difference = plane_wave_vectors[:, None, :] - plane_wave_vectors[None, :, :]
    matrix = np.zeros(difference.shape[:2], dtype=np.complex128)
    for g, v_g in potential:
        matrix[np.all(difference == np.array(g), axis=-1)] += v_g
    return matrix


def _get_obtuse_superbase(
    lattice: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.int64]]:
    """Get an obtuse superbase of a lattice of up to three dimensions, by Selling's reduction: the integer coefficients, on the basis rows, of d + 1 vectors v_i which sum to zero with v_i . v_j <= 0 for i != j.

    From the superbase -sum_i a_i, a_1, ..., a_d, each step flips a vector v_i
    with v_i . v_j > 0 and adds 2 v_i to the others, which keeps the sum zero
    and lowers sum_i |v_i|^2, so it ends (Conway and Sloane 1992).
    """
    n_dim = lattice.shape[0]
    coefficients = np.vstack(
        [-np.ones((1, n_dim), dtype=np.int64), np.eye(n_dim, dtype=np.int64)]
    )
    while True:
        vectors = coefficients @ lattice
        gram = vectors @ vectors.T
        scale = float(np.max(np.diag(gram)))
        np.fill_diagonal(gram, -np.inf)
        i, j = np.unravel_index(np.argmax(gram), gram.shape)
        if gram[i, j] <= 1e-12 * scale:
            return coefficients
        others = [k for k in range(n_dim + 1) if k not in {i, j}]
        coefficients[others] += (2 // len(others)) * coefficients[i]
        coefficients[i] *= -1


def get_friction_directions(
    reciprocal_lattice_vectors: np.ndarray[Any, np.dtype[np.float64]],
) -> Terms:
    """Get the direction c and weight w of each pair of Lindblad operators e^{+-i q x}, q = c @ reciprocal, which give isotropic friction.

    The operators of the direction q damp only the momentum along it, and
    for small displacements the friction acts through
    W = sum_j w_j n_j n_j^T, with n_j = q_j / |q_j|, which must be the
    identity. Each direction also adds an error in the friction which grows
    as |q_j|^2 (`_get_friction_error`). With an obtuse superbase v_i of the
    lattice (`_get_obtuse_superbase`), Selling's identity
    1 = sum_{i<j} (-v_i . v_j) q_ij q_ij^T / (2 pi)^2, for q_ij the reciprocal
    vector with q_ij . v_k = 2 pi (delta_ik - delta_jk), gives the weights
    w_ij = -v_i . v_j |q_ij|^2 / (2 pi)^2: the two axes, each of weight 1, of
    a square or rectangular lattice, and the three shortest directions, each
    of weight 2 / 3, of a hexagonal one. These are the weights of least
    sum_j w_j |q_j|^2 (the solution of that linear program over the
    reciprocal lattice, for square, hexagonal, cubic, fcc, bcc and random
    lattices in one to three dimensions).
    """
    n_dim = reciprocal_lattice_vectors.shape[0]
    lattice = 2 * np.pi * np.linalg.inv(reciprocal_lattice_vectors).T
    superbase = _get_obtuse_superbase(lattice)
    vectors = superbase @ lattice
    gram = vectors @ vectors.T
    pairs = [
        (i, j)
        for i in range(n_dim + 1)
        for j in range(i + 1, n_dim + 1)
        if -gram[i, j] > 1e-12 * np.max(np.diag(gram))
    ]
    # q_ij . v_k = 2 pi (delta_ik - delta_jk), on the basis v_1, ..., v_d
    targets = np.array([np.eye(n_dim + 1)[i] - np.eye(n_dim + 1)[j] for i, j in pairs])[
        :, 1:
    ]
    directions = np.rint(
        np.linalg.solve(superbase[1:].astype(float), targets.T).T
    ).astype(np.int64)
    # One of each pair c, -c: the first non-zero component is positive
    first = directions[np.arange(len(directions)), np.argmax(directions != 0, axis=1)]
    directions *= np.sign(first)[:, None]
    q = directions @ reciprocal_lattice_vectors
    weights = -gram[tuple(np.array(pairs).T)] * np.sum(q**2, axis=1) / (2 * np.pi) ** 2
    return tuple(
        (tuple(int(i) for i in c), float(w))
        for c, w in zip(directions, weights, strict=True)
    )


def _get_friction_error(q: float) -> float:
    """Get the relative error in the friction from a Lindblad operator e^{i q x}.

    The operators e^{+-i q x} / q are a periodic stand-in for the coupling to
    x. They destroy the coherence between positions separated by s at a rate
    proportional to 2 (1 - cos(q s)) / q^2, rather than s^2. The error is taken
    at s = 1, the coherence length of a free particle, where it is close to
    q^2 / 12.
    """
    return float(1 - 2 * (1 - np.cos(q)) / q**2)


def _get_period_count(
    reciprocal_lattice_vectors: np.ndarray[Any, np.dtype[np.float64]],
    friction_directions: Terms,
    friction_tol: float,
) -> int:
    """Get the fewest periods of the potential for which the friction error is below friction_tol.

    With n periods in the cell, the Lindblad operators have the wavevectors
    q = c @ reciprocal / n, and the error is that of the longest
    (`_get_friction_error`).
    """
    q_max = max(
        float(np.linalg.norm(c @ reciprocal_lattice_vectors))
        for c, _ in friction_directions
    )
    n_periods = 1
    # Below the first zero of the error at q = 2 pi it grows with q
    while q_max / n_periods > np.pi or (
        _get_friction_error(q_max / n_periods) > friction_tol
    ):
        n_periods += 1
    return n_periods


def build_model(
    system: PeriodicSystem,
    config: CaldeiraLeggettConfig,
    *,
    cutoff: float,
    plane_wave_factor: float,
) -> Model:
    """Build the model of a periodic system, in natural units, for bands up to the cutoff above the saddle (`Model.cutoff`).

    A state of energy E has a kinetic energy of at most E - V_min where it is
    classically allowed, and its plane wave components fall off beyond that,
    so the plane waves reach plane_wave_factor times the height of the
    cutoff above the minimum of the potential, measured from the saddle
    (the ground state, from which the cutoff is measured if it is higher, is
    not known until the bands are). How high the potential rises beyond that
    does not matter: a band below the top of the potential never reaches it.
    """
    kbt = system.kbt
    time = system.units.hbar / kbt
    length = system.units.hbar / np.sqrt(system.m * kbt)
    units = unit_with_trajectory_scale(
        system.units, length=length, time=time, momentum=system.m * length / time
    )

    natural = system.with_units(units)
    reciprocal_lattice_vectors = get_reciprocal_lattice_vectors(natural, 1.0)
    potential = get_potential_terms(natural)
    friction_directions = get_friction_directions(reciprocal_lattice_vectors)
    n_periods = _get_period_count(
        reciprocal_lattice_vectors, friction_directions, config.friction_tol
    )
    saddle_energy, minimum = get_saddle_energy(potential, len(system.lattice_vectors))
    plane_wave_energy = plane_wave_factor * (saddle_energy + cutoff - minimum)
    # Every crystal momentum shares the vectors G, so they reach the kinetic
    # energy cutoff around the crystal momentum furthest from zero. A shift
    # across the edge of the zone of the cell maps G to G + dG, with dG one of
    # the primitive vectors, so one more is added for every plane wave within
    # the cutoff to stay in the basis after a shift
    crystal_momenta = _get_crystal_momenta(
        n_periods, len(reciprocal_lattice_vectors)
    ) @ (reciprocal_lattice_vectors / n_periods)
    radius = (
        np.sqrt(2 * plane_wave_energy)
        + np.linalg.norm(crystal_momenta, axis=-1).max()
        + np.linalg.norm(reciprocal_lattice_vectors, axis=-1).max()
    )
    return Model(
        system=natural,
        n_periods=n_periods,
        friction_directions=friction_directions,
        plane_wave_vectors=get_vectors_within(reciprocal_lattice_vectors, radius),
        saddle_energy=saddle_energy,
        cutoff=cutoff,
        plane_wave_factor=plane_wave_factor,
    )
