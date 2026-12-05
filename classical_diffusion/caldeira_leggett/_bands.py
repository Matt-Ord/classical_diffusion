# cspell: ignore eigh eigvalsh Hamiltonians
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.linalg

from classical_diffusion.caldeira_leggett._model import get_plane_wave_potential

if TYPE_CHECKING:
    from collections.abc import Iterator

    from classical_diffusion._periodic import IntVector
    from classical_diffusion.caldeira_leggett._model import (
        Model,
    )


@dataclass(frozen=True, kw_only=True)
class Bands:
    """The Bloch eigenstates of a model, at each crystal momentum kappa of the cell.

    The plane waves of every crystal momentum are k = kappa + G for the same
    reciprocal lattice vectors G (`Model.plane_wave_vectors`), in the same
    order, so every crystal momentum is handled at once.
    """

    model: Model
    energies: np.ndarray[Any, np.dtype[np.float64]]
    """The band energies, (n_crystal_momenta, n_bands)."""
    vectors: np.ndarray[Any, np.dtype[np.complex128]]
    """The plane wave coefficients of each band, (n_crystal_momenta, n_plane_waves, n_bands)."""


def _get_momentum_index(
    model: Model, n: np.ndarray[Any, np.dtype[np.int64]]
) -> np.ndarray[Any, np.dtype[np.int64]]:
    """Get the flat index of the crystal momentum of each integer vector n."""
    shape = (model.n_periods,) * model.n_dim
    return np.ravel_multi_index(tuple(np.mod(n, model.n_periods).T), shape)


def get_shifted_momentum_index(
    model: Model, shift: IntVector
) -> np.ndarray[Any, np.dtype[np.int64]]:
    """Get the flat index of kappa + shift, for each kappa."""
    return _get_momentum_index(model, model.crystal_momenta + np.asarray(shift))


def _get_wavevectors(model: Model) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Get the wavevectors k = kappa + G of every plane wave, (n_crystal_momenta, n_plane_waves, n_dim)."""
    return (model.crystal_momenta @ model.cell_reciprocal_lattice_vectors)[
        :, None, :
    ] + model.plane_wave_vectors @ model.reciprocal_lattice_vectors


def _get_hamiltonians(
    model: Model,
) -> Iterator[np.ndarray[Any, np.dtype[np.complex128]]]:
    """Get the plane wave Hamiltonian at each crystal momentum in turn, with the potential found once."""
    potential = get_plane_wave_potential(model.plane_wave_vectors, model.potential)
    for k in _get_wavevectors(model):
        yield potential + 0.5 * np.sum(k**2, axis=-1)[:, None] * np.eye(len(k))


def get_energies(model: Model) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Get every energy of the plane wave Hamiltonian at each crystal momentum, (n_crystal_momenta, n_plane_waves)."""
    return np.array([scipy.linalg.eigvalsh(h) for h in _get_hamiltonians(model)])


def _get_band_count(
    model: Model, energies: np.ndarray[Any, np.dtype[np.float64]], cutoff: float
) -> int:
    """Get the number of bands whose lowest energy, over the crystal momenta, is within the cutoff of the higher of the ground state and the saddle energy.

    Diffusion is carried by the states near the saddle, which a particle
    crosses to hop between sites, so the cutoff is measured from it. The
    lowest energy of band b is below a cutoff exactly when some crystal
    momentum has more than b energies below it, so the number of bands is the
    most energies below the cutoff at any crystal momentum.
    """
    top = max(energies.min(), model.saddle_energy) + cutoff
    return max(int(np.count_nonzero(energies < top, axis=-1).max()), 1)


def get_bands(
    model: Model, energies: np.ndarray[Any, np.dtype[np.float64]] | None = None
) -> Bands:
    """Diagonalize the Hamiltonian at each crystal momentum of the cell, and keep the bands within model.cutoff (`_get_band_count`).

    The cutoff is chosen from the weight the steady state and each sector
    leave in the highest bands (`_caldeira_leggett._get_basis`). The plane
    wave Hamiltonian is diagonalized one crystal momentum at a time, first
    for its energies (unless given, `get_energies`), then for the vectors of
    the bands kept only, which is cheaper than all of its vectors and holds
    one Hamiltonian at once.
    """
    if energies is None:
        energies = get_energies(model)
    n_bands = _get_band_count(model, energies, model.cutoff)
    kept = [
        scipy.linalg.eigh(h, subset_by_index=(0, n_bands - 1))
        for h in _get_hamiltonians(model)
    ]
    return Bands(
        model=model,
        energies=np.array([e for e, _ in kept]),
        vectors=np.array([v for _, v in kept]),
    )


def get_next_cutoff(
    model: Model, energies: np.ndarray[Any, np.dtype[np.float64]], cutoff: float
) -> float:
    """Get the cutoff raised, if it keeps no more bands than model.cutoff, to just keep one more."""
    n_bands = _get_band_count(model, energies, model.cutoff)
    if (
        _get_band_count(model, energies, cutoff) > n_bands
        or n_bands >= energies.shape[1]
    ):
        return cutoff
    bottom = float(np.sort(energies, axis=-1)[:, n_bands].min())
    return bottom - max(energies.min(), model.saddle_energy) + 1e-6


def get_edge_weight(bands: Bands) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Get the weight of each band on the outermost plane waves, those within the longest primitive reciprocal lattice vector of the largest |k|, (n_crystal_momenta, n_bands).

    A band which the plane waves resolve has none there.
    """
    model = bands.model
    norms = np.linalg.norm(_get_wavevectors(model), axis=-1)
    outer = (
        norms
        > norms.max() - np.linalg.norm(model.reciprocal_lattice_vectors, axis=-1).max()
    )
    return np.sum(np.abs(bands.vectors) ** 2 * outer[..., None], axis=1)


def get_basis_map(
    old_bands: Bands, new_bands: Bands
) -> np.ndarray[Any, np.dtype[np.complex128]]:
    """Get <new, m|old, n> at each crystal momentum, (n_crystal_momenta, n_new, n_old), for plane waves of old which are all in new.

    Both models share the cell, so a state X in the old bands is
    W X W^dagger in the new ones, its projection onto their span.
    """
    old, new = old_bands.model, new_bands.model
    index = {tuple(g): i for i, g in enumerate(new.plane_wave_vectors.tolist())}
    rows = np.array([index[tuple(g)] for g in old.plane_wave_vectors.tolist()])
    return new_bands.vectors[:, rows, :].conj().swapaxes(-1, -2) @ old_bands.vectors


def get_shift_operator(
    bands: Bands, shift: IntVector
) -> np.ndarray[Any, np.dtype[np.complex128]]:
    """Get the band matrix elements of the operator e^{i q x}, for q = shift @ cell_reciprocal_lattice_vectors.

    e^{i q x} maps the plane wave kappa + G to kappa + shift + G, which is the
    plane wave kappa' + G + dG of the crystal momentum kappa' in its range,
    so it permutes the reciprocal lattice vectors. The returned array D has
    shape (n_crystal_momenta, n_bands, n_bands), where
    D[kappa] = <kappa + shift, m| e^{i q x} |kappa, n>. Plane waves shifted
    outside the basis are dropped.
    """
    model = bands.model
    target = get_shifted_momentum_index(model, shift)
    vectors = model.plane_wave_vectors
    n_plane_waves = len(vectors)
    shift_g = (
        model.crystal_momenta + np.asarray(shift) - model.crystal_momenta[target]
    ) // model.n_periods
    # A table of the index of each G, over a box which holds every G + dG
    radius = int(np.abs(vectors).max()) + int(np.abs(shift_g).max())
    box = (2 * radius + 1,) * model.n_dim

    def flat(
        g: np.ndarray[Any, np.dtype[np.int64]],
    ) -> np.ndarray[Any, np.dtype[np.int64]]:
        return np.ravel_multi_index(tuple(np.moveaxis(g + radius, -1, 0)), box)

    table = np.full(np.prod(box), n_plane_waves)
    table[flat(vectors)] = np.arange(n_plane_waves)
    index = table[flat(vectors[None, :, :] + shift_g[:, None, :])]
    # The plane wave of index n_plane_waves, outside the basis, is zero
    padded = np.concatenate(
        [bands.vectors, np.zeros_like(bands.vectors[:, :1])], axis=1
    )
    # <kappa', m| e^{i q x} |kappa, n> = sum_G U_kappa'[G + dG, m]^* U_kappa[G, n]
    shifted = padded[target[:, None], index]
    return shifted.conj().swapaxes(-1, -2) @ bands.vectors


def get_velocity(
    bands: Bands, direction: np.ndarray[Any, np.dtype[np.float64]]
) -> np.ndarray[Any, np.dtype[np.complex128]]:
    """Get the band matrix elements of the velocity k . direction, (n_crystal_momenta, n_bands, n_bands).

    Shifting every wavevector by theta adds theta . k + theta^2 / 2 to the
    Hamiltonian, so this is the derivative of the Hamiltonian with respect
    to an offset of the grid along the direction, within the span of the
    bands (k . p perturbation theory).
    """
    model = bands.model
    velocity = _get_wavevectors(model) @ direction
    return bands.vectors.conj().swapaxes(-1, -2) @ (velocity[..., None] * bands.vectors)
