# cspell: ignore indptr kron tocsr
"""The Kramers operator in its real form, in scaled Hermite functions of the momentum and plane waves of the position, as a sparse matrix."""

import functools
import itertools
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse

from classical_diffusion._periodic import get_saddle_energy
from classical_diffusion.kramers._model import get_rows

if TYPE_CHECKING:
    from classical_diffusion.kramers._model import (
        Model,
    )


def get_hermite_indices(
    n_dim: int, max_order: int
) -> np.ndarray[Any, np.dtype[np.int64]]:
    """Get the multi-indices (n_1, ..., n_d) of total order up to max_order, (n_hermite, n_dim), lowest order first."""
    indices = [
        n
        for total in range(max_order + 1)
        for n in itertools.product(range(total + 1), repeat=n_dim)
        if sum(n) == total
    ]
    return np.array(indices, dtype=np.int64).reshape(-1, n_dim)


_THERMAL_WIDTH = np.sqrt(2.0)
"""The width s of the Hermite functions h_n(p / s) / sqrt(s) whose first is sqrt of the Maxwellian, e^{-p^2 / 4}."""


def get_momentum_reach(model: Model) -> float:
    """Get the momentum, in thermal momenta, which the Hermite functions must reach: sqrt(2 (E_s + 25)).

    A particle diffuses by crossing the saddle of the potential at energy
    E_s above its minimum (`get_saddle_energy`), so the momenta that carry
    it reach sqrt(2 E_s) at the bottom of a well, and the Boltzmann factor
    e^{-25} beyond 25 k_B T more is negligible at any tolerance. For lithium
    on Cu(111) (E_s = 0.6 k_B T) this is 7.2 thermal momenta: a reach of
    8 sqrt(2) needed Hermite functions to above order 80 for its ISF in 2D,
    a reach of 5 sqrt(2) to order 44, and below that the tail of the
    Maxwellian is cut. For hydrogen (E_s = 10.5 k_B T) it is 8.4: with
    7.1, D converged only algebraically in the order.
    """
    return _get_momentum_reach(tuple(model.potential), model.n_dim)


@functools.cache
def _get_momentum_reach(potential: tuple, n_dim: int) -> float:
    saddle, minimum = get_saddle_energy(potential, n_dim)
    return float(np.sqrt(2 * (saddle - minimum + _MARGIN)))


_MARGIN = 25.0
"""The energy above the saddle, in units of k_B T, up to which the Hermite functions resolve the momentum."""


def get_width(max_order: int, reach: float) -> float:
    """Get the width s of the Hermite functions h_n(p / s) / sqrt(s) up to an order, which reach the momentum `reach` (in thermal momenta).

    The Hermite functions up to order N reach |p| ~ s sqrt(2 N + 1), and
    resolve structure in p of size ~ s / sqrt(2 N). Those whose first is the
    root of the Maxwellian (s = sqrt 2) reach ever further into the tail of
    the Maxwellian as N grows, while the structure that needs N, the
    filaments of phase mixing and the boundary layer of the separatrix at
    low friction, lies within the reach (`get_momentum_reach`). So once they
    pass it, the width shrinks to keep the reach, which resolves that
    structure with ~ gamma^{-1/2} functions rather than ~ 1 / gamma: for D
    of lithium on Cu(111) at 1e10 s^-1, 512 rather than 32768.
    """
    return min(_THERMAL_WIDTH, reach / np.sqrt(2 * max_order + 1))


def get_real_ladders(
    max_order: int, width: float
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], ...]:
    """Get the real matrices P, D and R on the Hermite order of one component, up to max_order, of which the real form of the Kramers operator is built (`build_real_operator`).

    p, d/dp and the friction -d^2/dp^2 + p^2 / 4 - 1 / 2 in the Hermite
    functions of the width, with the amplitude of order n multiplied by
    i^n, are i P, i D and R: p and d/dp are odd, and the friction even.
    Each is found in two more functions, so the products are exact, then cut.
    """
    size = max_order + 3
    lowering = np.diag(np.sqrt(np.arange(1, size)), 1)
    q = (lowering + lowering.T) / np.sqrt(2)
    dq = (lowering - lowering.T) / np.sqrt(2)
    p = width * q
    dp = dq / width
    friction = -dp @ dp + p @ p / 4 - np.eye(size) / 2
    keep = slice(0, max_order + 1)
    phase = np.diag(1j ** np.arange(max_order + 1))
    p, dp, friction = (phase.conj() @ m[keep, keep] @ phase for m in (p, dp, friction))
    return p.imag, dp.imag, friction.real


def _on_indices(
    matrix: np.ndarray[Any, np.dtype[np.float64]],
    indices: np.ndarray[Any, np.dtype[np.int64]],
    j: int,
) -> scipy.sparse.csr_array:
    """Lift a matrix on the order of component j to the multi-indices, where every other component is unchanged."""
    lookup = {tuple(int(i) for i in n): k for k, n in enumerate(get_rows(indices))}
    rows, cols, values = [], [], []
    for k, n in enumerate(get_rows(indices)):
        for m_j in np.flatnonzero(matrix[:, n[j]]):
            m = [int(i) for i in n]
            m[j] = int(m_j)
            target = lookup.get(tuple(m))
            if target is not None:
                rows.append(target)
                cols.append(k)
                values.append(matrix[m_j, n[j]])
    size = len(indices)
    return scipy.sparse.csr_array((values, (rows, cols)), shape=(size, size))


@functools.cache
def _get_momentum_overlaps(
    max_order: int, width: float
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]
]:
    """Get the components of psi_0 and p psi_0 on the Hermite functions of the width, psi_0^2 the Maxwellian.

    The integrals are found by the trapezoid rule on a fine grid, exact to
    round off for these Gaussians.
    """
    p = np.linspace(-40, 40, 16001)
    step = p[1] - p[0]
    psi = (2 * np.pi) ** -0.25 * np.exp(-(p**2) / 4)
    q = p / width
    # The orthonormal Hermite functions, by their stable recurrence
    h = np.zeros((max_order + 1, len(p)))
    h[0] = np.pi**-0.25 * np.exp(-(q**2) / 2)
    if max_order > 0:
        h[1] = np.sqrt(2) * q * h[0]
    for n in range(2, max_order + 1):
        h[n] = np.sqrt(2 / n) * q * h[n - 1] - np.sqrt((n - 1) / n) * h[n - 2]
    h /= np.sqrt(width)
    return h @ psi * step, h @ (p * psi) * step


def get_force_shifts(
    model: Model,
) -> list[
    tuple[
        tuple[int, ...],
        np.ndarray[Any, np.dtype[np.float64]],
        np.ndarray[Any, np.dtype[np.float64]],
    ]
]:
    """Get the shift c of each term of grad V, with the real and imaginary parts of its coefficient f = i q_c V_c, q_c = c @ reciprocal, for each j.

    In the real form, the force term D_j (i F_j) (`get_real_ladders`) is
    -D_j Im F_j, real, and i D_j Re F_j, which only a potential that is not
    even has (`is_even`).
    """
    out = []
    for c, v in model.potential:
        if any(c):
            f = 1j * complex(v) * (np.array(c) @ model.reciprocal_lattice_vectors)
            out.append((tuple(int(i) for i in c), f.real, f.imag))
    return out


def get_parity(
    indices: np.ndarray[Any, np.dtype[np.int64]], n_waves: int, *, doubled: bool
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Get the parity J = (-1)^{|n|} of each unknown of the real form, with the plane waves fastest, and (J, J) in the doubled form."""
    parity = np.repeat(
        np.asarray(1.0 - 2.0 * (indices.sum(axis=1) % 2), dtype=np.float64), n_waves
    )
    return np.tile(parity, 2) if doubled else parity


def build_real_operator(
    model: Model,
    vectors: np.ndarray[Any, np.dtype[np.int64]],
    indices: np.ndarray[Any, np.dtype[np.int64]],
    width: float,
    delta_k: np.ndarray[Any, np.dtype[np.float64]],
) -> scipy.sparse.csr_array:
    """Get the Kramers operator at K in its real form, on the Hermite multi-indices of the width and the plane waves, as a sparse matrix.

    In the frame symmetrised by the equilibrium, the Kramers operator is
    L = -p . (grad - i K) + grad V . grad_p - gamma sum_j (-d_j^2 + p_j^2 / 4 - 1 / 2),
    where the first two terms are anti-Hermitian and odd in p and the last
    Hermitian and even, so L^dag = P L P for the parity P of the momentum.
    In Hermite functions of the momentum (`get_width`), which are
    orthonormal and of parity (-1)^{|n|}, and plane waves of the position,
    with the amplitude of each multiplied by i^{|n|} (`get_real_ladders`), it is

        L = sum_j [P_j (G - K)_j - D_j Im F_j - gamma R_j] + i sum_j D_j Re F_j,

    with F_j the shift of the plane waves by grad V (`get_force_shifts`).
    For an even potential the last term vanishes, and L is real and
    J-symmetric, L^T = J L J with J = (-1)^{|n|} (`get_parity`). Otherwise
    L = A + i B acts on the doubled space (Re x, Im x) as
    [[A, -B], [B, A]], real and J-symmetric with the parity (J, J). The
    unknowns are ordered with the plane waves fastest. The matrix-free
    stencil applies the same operator (`build_matrix_free_operator`).
    """
    p, dp, friction = get_real_ladders(int(indices.sum(axis=1).max()), width)
    k = vectors @ model.reciprocal_lattice_vectors - delta_k
    lookup = {tuple(int(i) for i in v): n for n, v in enumerate(get_rows(vectors))}
    shifts = get_force_shifts(model)

    def shift_matrix(coefficients: list[float]) -> scipy.sparse.csr_array:
        """Get the shift of the plane waves by each c of grad V, times its coefficient, truncated to the plane waves."""
        rows, cols, values = [], [], []
        for (shift, _, _), coefficient in zip(shifts, coefficients, strict=True):
            for source, v in enumerate(get_rows(vectors)):
                target = lookup.get(tuple(int(i) for i in v + np.array(shift)))
                if target is not None:
                    rows.append(target)
                    cols.append(source)
                    values.append(coefficient)
        size = len(vectors)
        return scipy.sparse.csr_array((values, (rows, cols)), shape=(size, size))

    identity = scipy.sparse.identity(len(vectors), format="csr")
    a = scipy.sparse.csr_array((len(indices) * len(vectors),) * 2)
    b = scipy.sparse.csr_array(a.shape)
    for j in range(model.n_dim):
        lifted_dp = _on_indices(dp, indices, j)
        a += scipy.sparse.kron(
            _on_indices(p, indices, j), scipy.sparse.diags_array(k[:, j])
        )
        a -= scipy.sparse.kron(lifted_dp, shift_matrix([f[j] for _, _, f in shifts]))
        a -= model.friction * scipy.sparse.kron(
            _on_indices(friction, indices, j), identity
        )
        if not is_even(model):
            b += scipy.sparse.kron(
                lifted_dp, shift_matrix([f[j] for _, f, _ in shifts])
            )
    operator = (
        scipy.sparse.csr_array(a)
        if is_even(model)
        else scipy.sparse.block_array([[a, -b], [b, a]], format="csr")
    )
    operator.sum_duplicates()
    operator.eliminate_zeros()
    return operator


def is_even(model: Model) -> bool:
    """Whether the potential is even about the origin (every V_G real), so that the Kramers operator has a real form of its own size.

    Otherwise its real form is the doubled one of `build_real_operator`, and
    every state in it is a complex state x stored as (Re x, Im x)
    (`_to_real`).
    """
    return all(
        abs(complex(v).imag) <= 1e-14 * max(abs(complex(v)), 1e-300)
        for _, v in model.potential
    )


def _to_real(x: np.ndarray, *, even: bool) -> np.ndarray:
    """Get a complex state in the real form: its real part if the potential is even, or (Re x, Im x) in the doubled space."""
    return x.real if even else np.concatenate([x.real, x.imag])


def get_start(
    indices: np.ndarray[Any, np.dtype[np.int64]],
    width: float,
    amplitude: np.ndarray[Any, np.dtype[np.float64]]
    | np.ndarray[Any, np.dtype[np.complex128]],
    direction: np.ndarray[Any, np.dtype[np.float64]] | None = None,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Get w psi_0(p), or e . p w psi_0(p) for a direction, in the real form (times a phase of i for the velocity, which is odd).

    In Hermite functions of the thermal width this is w in the slot n = 0
    (or e_j); in narrower ones psi_0 spreads over the even orders. The
    amplitude w = e^{-V / 2} on the plane waves is real for an even
    potential, and the state is then real; otherwise it is complex and the
    state is in the doubled real form (`_to_real`).
    """
    max_order = int(indices.sum(axis=1).max())
    even, odd = _get_momentum_overlaps(max_order, width)
    n_dim = indices.shape[1]
    phase = (1j ** -indices.sum(axis=1)).astype(complex)
    coefficient = np.zeros(len(indices), dtype=complex)
    components = range(n_dim) if direction is not None else [None]
    for j in components:
        term = np.ones(len(indices), dtype=complex)
        for i in range(n_dim):
            term *= (odd if i == j else even)[indices[:, i]]
        coefficient += term if j is None or direction is None else term * direction[j]
    coefficient *= phase
    if direction is not None:
        # The odd orders carry a phase of +-i: drop the common factor
        coefficient *= 1j
    amplitude = np.asarray(amplitude)
    even = not np.iscomplexobj(amplitude) or not np.any(amplitude.imag)
    return _to_real(np.kron(coefficient.real, amplitude), even=bool(even))
