"""The time evolution of a measurement of exp(L t) X_0, by two-sided Lanczos (Pade via Lanczos)."""

# cspell: ignore vdot fori finfo jitted LAPACK's Strakos Tichy Liouvillians Feldmann Freund rebiorthogonalization gammaln
import dataclasses
import warnings
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse
import scipy.sparse.linalg

from classical_diffusion.caldeira_leggett._linear import (
    EigenLiouvillian,
    apply_adjoint_split,
    apply_eigen,
    apply_split,
    inner,
    magnitudes,
    multiply,
    split,
    to_eigen,
)
from classical_diffusion.caldeira_leggett._tridiagonal import (
    continued_fraction,
    get_poles,
    get_size,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from classical_diffusion.caldeira_leggett._config import EvolutionConfig


_BLOCK = 25
"""The Lanczos steps of each block, after which convergence is checked.

The transform of F_m at points from 1 / span to the width of T is a
continued fraction of the tridiagonal, O(m), checked on the device after
each block (`_advance`); only once it agrees are the poles of the
tridiagonal found, O(m^3) by LAPACK (`get_poles`).
"""
_TRANSFER_BLOCK = 10
"""The steps of each block of the solve for the transfer function, which converges in tens of steps."""
# There is no test for a near breakdown (a small cosine |<w, v>| / (|w| |v|)
# of the next pair of Lanczos vectors): small cosines are common for these
# non-normal Liouvillians and harmless (3.8e-9 to 4e-5 over the benchmark,
# 1e-13 at 3 |G| for H in 1D with the ISF within 8e-7). A threshold of
# 100 eps stopped a free particle at 0.2 ps^-1 after 19 steps, where the
# recurrence carried on reaches an invariant space whose ISF (`_get_exact_values`)
# matches a dense exp(L t) to 5e-16. The error tests decide convergence.
# The one exact breakdown, a measurement orthogonal to X_0 (F(0) = 0), is
# cured by splitting the measurement (`get_reduced_evolution`).
_FREQUENCIES = 16
"""The frequencies, from 1 to 1000 times the real part on each side of zero, at which the transform of F_m is compared between blocks before it is evaluated in time."""


def _trace(x: jax.Array) -> jax.Array:
    """Get the trace of a state in the bands, summed over kappa."""
    return jnp.einsum("kaa->", x)


_LINES = 24
"""The most lines Re s' = a of the screen of the transform of F_m, a decade apart from 1 / span (`_screen`): T of width up to 1e23 / span."""


def _get_max_steps(start: jax.Array) -> int:
    """Get the most Lanczos steps of a recurrence from a state of the sector (steps_per_state)."""
    # The most Lanczos steps, per state of the sector (`_get_max_steps`).
    #
    # Exact two-sided Lanczos ends by n steps in a sector of n states, but in
    # finite precision, without rebiorthogonalization, copies of converged poles
    # fill more: underdamped hydrogen (gamma = 0.01 / ps, 150 K, 360 states) over
    # 2000 ps needs 2,000 to 2,300 steps at 0.05 |G| (6.4 per state), lithium at
    # 300 K with gamma = 0.05 / ps (1,800 states) 3,500 at 0.3 |G|, and at most
    # 0.7 per state for hydrogen at 100 and 1000 times its mass and xenon.
    steps_per_state = 10
    return steps_per_state * start.size


@jax.tree_util.register_dataclass
@dataclass(frozen=True, kw_only=True)
class _Progress:
    """The errors of successive blocks of a recurrence, on the device, to tell a floor set by round off from slow convergence."""

    tolerance: jax.Array
    """The tolerance asked for, absolute."""
    floor: jax.Array
    """The error, absolute, below which a stall is round off (1e-8)."""
    precision: jax.Array
    """The error, absolute, that round off of the recurrence leaves (`_Recurrence.roundoff`)."""
    errors: jax.Array
    """The errors of the blocks so far, at most one per block of the most steps, the first `count` of them."""
    count: jax.Array

    @staticmethod
    def start(
        tolerance: float | jax.Array, floor: float | jax.Array, max_steps: int
    ) -> _Progress:
        return _Progress(
            tolerance=jnp.asarray(tolerance, float),
            floor=jnp.asarray(floor, float),
            precision=jnp.zeros(()),
            errors=jnp.zeros(max_steps // _TRANSFER_BLOCK + 2),
            count=jnp.zeros((), int),
        )

    @property
    def reached(self) -> jax.Array:
        """The tolerance that can be reached: the one asked for, or the precision of the recurrence, or once stalled at its floor, twice the floor."""
        # The estimate is of the order of the error: twice it, so that an
        # error at the estimate does not stop each agreement
        reached = jnp.maximum(self.tolerance, 2 * self.precision)
        index = jnp.arange(self.errors.shape[0])
        recent = jnp.where(
            # The blocks over which an error that has not halved has stalled at its floor.
            (index >= self.count - 4) & (index < self.count),
            self.errors,
            jnp.inf,
        ).min()
        before = jnp.where(index < self.count - 4, self.errors, jnp.inf).min()
        stalled = (self.count > 4) & (recent <= self.floor) & (recent >= 0.5 * before)  # ruff:ignore[magic-value-comparison]
        return jnp.where(stalled, jnp.maximum(reached, 2 * recent), reached)

    def append(self, error: jax.Array, *, where: jax.Array | bool = True) -> _Progress:
        """Append an error, if where."""
        return dataclasses.replace(
            self,
            errors=self.errors.at[self.count].set(
                jnp.where(where, error, self.errors[self.count])
            ),
            count=self.count + jnp.where(where, 1, 0),
        )


@jax.jit
def _get_reached(progress: _Progress) -> jax.Array:
    return progress.reached


def _warn(what: str, reached: float, tolerance: float) -> None:
    if reached > tolerance:
        warnings.warn(
            f"{what} is accurate to about {reached:.1e} (absolute) from round"
            f" off, above the {tolerance:.1e} asked for",
            stacklevel=4,
        )


class _BreakdownError(Exception):
    """An exact breakdown of the two-sided Lanczos recurrence at its start: a measurement orthogonal to the start, F(0) = 0."""


def _operators(
    eigen: EigenLiouvillian, shift: jax.Array, *, preconditioned: bool
) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    """Get A and A^dagger on split states: L - shift, or (L - shift) M, preconditioned on the right by M = (N - shift)^-1 for N the no-jump part."""
    if not preconditioned:
        return (
            lambda v: apply_split(eigen, v, shift),
            lambda w: apply_adjoint_split(eigen, w, shift),
        )
    inverse = 1 / (eigen.rates - shift)
    return (
        lambda v: apply_split(eigen, multiply(inverse, v), shift),
        lambda w: multiply(inverse.conj(), apply_adjoint_split(eigen, w, shift)),
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, kw_only=True)
class _Recurrence:
    """The two-sided Lanczos recurrence of A from (start, measurement), on the device: the last two pairs of vectors, and the coefficients of T so far.

    The right vectors v have unit norm and the left w are scaled so that
    <w, v> = 1. Then A V = V T + delta v_{m+1} e_m^T and
    A^dagger W = W T^dagger + beta^* w_{m+1} e_m^T, for T tridiagonal with
    alpha on the diagonal, beta above and delta below. The measurement of
    exp(A t) start is about scale e_1^T exp(t T_m) e_1, which matches the
    first 2m moments <measurement, A^k start>.
    """

    vectors: tuple[jax.Array, ...]
    """v, w, the v and w before them, split into real and imaginary parts (`split`), and the last beta and delta."""
    alpha: jax.Array
    """The diagonal of T, at least the padded size (`get_poles`) of the most steps, the first `steps` of it."""
    coupling: jax.Array
    """beta_k delta_k, the products of the off-diagonals of T, as long as alpha, zero beyond the steps."""
    steps: jax.Array
    invariant: jax.Array
    """Whether the Krylov space is invariant, so that T_m is exact."""
    roundoff: jax.Array
    """The relative error of the coefficients from round off: the sum over the steps of eps times the cancellation in <w_hat, v_hat> (`_take`)."""

    @staticmethod
    def start(
        start: jax.Array, measurement: jax.Array, scale: jax.Array, max_steps: int
    ) -> _Recurrence:
        capacity = get_size(max_steps + _BLOCK)
        size = jnp.linalg.norm(start)
        v = start / size
        w = measurement * (size / jnp.conj(scale))
        zero, scalar = jnp.zeros_like(split(v)), jnp.zeros((), complex)
        return _Recurrence(
            vectors=(split(v), split(w), zero, zero, scalar, scalar),
            alpha=jnp.zeros(capacity, complex),
            coupling=jnp.zeros(capacity, complex),
            steps=jnp.zeros((), int),
            invariant=jnp.zeros((), bool),
            roundoff=jnp.zeros(()),
        )

    @property
    def stopped(self) -> jax.Array:
        return self.invariant


def _steps(
    eigen: EigenLiouvillian,
    vectors: tuple[jax.Array, ...],
    shift: jax.Array,
    *,
    steps: int,
    preconditioned: bool,
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """Take steps of the two-sided Lanczos recurrence, and get the new vectors and, for each step, alpha, beta, delta, |w_hat|, |w| and sum |w_hat| |v_hat|.

    Each step is one application of A, one of A^dagger and four reductions,
    with no basis kept. The vectors are split into their real and imaginary
    parts (`split`), as the products of L are real.
    """
    forward, backward = _operators(eigen, shift, preconditioned=preconditioned)

    def step(  # ruff:ignore[too-many-locals]
        i: int, state: tuple[tuple[jax.Array, ...], jax.Array]
    ) -> tuple[tuple[jax.Array, ...], jax.Array]:
        (v, w, v_last, w_last, beta, delta), out = state
        av, aw = forward(v), backward(w)
        alpha = inner(w, av)
        v_hat = av - multiply(alpha, v) - multiply(beta, v_last)
        w_hat = aw - multiply(alpha.conj(), w) - multiply(delta.conj(), w_last)
        v_squares, w_squares = magnitudes(v_hat), magnitudes(w_hat)
        delta_next = jnp.sqrt(v_squares.sum())
        beta_next = inner(w_hat, v_hat) / delta_next
        recorded = out.at[i].set(
            jnp.stack(
                [
                    alpha,
                    beta_next,
                    delta_next.astype(alpha.dtype),
                    jnp.sqrt(w_squares.sum()).astype(alpha.dtype),
                    jnp.sqrt(jnp.sum(w**2)).astype(alpha.dtype),
                    jnp.sum(jnp.sqrt(w_squares * v_squares)).astype(alpha.dtype),
                ]
            )
        )
        vectors = (
            v_hat / delta_next,
            multiply(1 / beta_next.conj(), w_hat),
            v,
            w,
            beta_next,
            delta_next.astype(alpha.dtype),
        )
        return vectors, recorded

    out = jnp.zeros((steps, 6), complex)
    return jax.lax.fori_loop(0, steps, step, (vectors, out))


def _get_exact(
    recurrence: _Recurrence, alpha: jax.Array, coupling: jax.Array, span: jax.Array
) -> jax.Array:
    """Get whether T_m is exact over the span to round off, at each new step.

    T_m matches the first 2 m moments of F, so the next step changes F_m by
    c_1 ... c_m t^{2m} / (2m)! (c_k the couplings), times at most
    exp(2 |T| t) for the higher moments, |T| <= max |alpha| + 2 max |c|^1/2.
    Over a span short against 1 / |T| this falls faster than geometrically,
    and once it is below eps of F(0) at two steps in a row, so that it is
    not a single near breakdown (a small c_k, which the next makes up for),
    F_m is F to round off: the recurrence has nothing more to find, and its
    next steps would only make T_m ill conditioned. For a free particle
    (barrier 0) over a few hops, |T| span ~ 5, F_m is exact from m = 5, and
    at m = 40 the near breakdowns of the steps since (cosines 4e-8) make
    T_m so ill conditioned (weights 350 times F(0)) that its poles give F_m
    wrong by 7e-5, and by 9e-3 at m = 50. Over a long span the bound is
    astronomical and never stops the recurrence.
    """
    m = recurrence.steps
    valid = jnp.arange(recurrence.alpha.shape[0]) < m
    logs = jnp.log(jnp.abs(coupling))
    width = jnp.maximum(
        jnp.where(valid, jnp.abs(recurrence.alpha), 0).max(),
        jax.lax.cummax(jnp.abs(alpha)),
    ) + 2 * jnp.sqrt(
        jnp.maximum(
            jnp.where(valid, jnp.abs(recurrence.coupling), 0).max(),
            jax.lax.cummax(jnp.abs(coupling)),
        )
    )
    # The bound of the change from the step after each: rows k = m + i + 1
    k = m + 1 + jnp.arange(alpha.shape[0])
    total = jnp.where(
        valid, jnp.log(jnp.abs(recurrence.coupling)), 0
    ).sum() + jnp.cumsum(logs)
    bound = (
        total
        + 2 * k * jnp.log(span)
        - jax.scipy.special.gammaln(2 * k + 1.0)
        + 2 * width * span
    )
    below = bound <= np.log(float(np.finfo(float).eps))
    return below & jnp.concatenate([jnp.zeros((), bool)[None], below[:-1]])


def _take(  # ruff:ignore[too-many-arguments]
    eigen: EigenLiouvillian,
    recurrence: _Recurrence,
    shift: jax.Array,
    norm: jax.Array,
    *,
    steps: int,
    preconditioned: bool,
    span: jax.Array | None = None,
) -> _Recurrence:
    """Take steps more, or fewer if the space becomes invariant, keeping the steps before (and the diagonal of that step).

    norm is the scale of A: the largest rate of its no-jump part, or 1
    preconditioned. With a span, the space is also invariant once T_m is
    exact over it (`_get_exact`).
    """
    # The norm of the next Lanczos vector, relative to the tridiagonal, below which the Krylov space is invariant and T_m exact.
    invariant_tol = 1e-13
    vectors, out = _steps(
        eigen, recurrence.vectors, shift, steps=steps, preconditioned=preconditioned
    )
    alpha, beta, delta, w_hat, w, magnitude = out.T
    # The next right or left vector vanishes: the space is invariant, and
    # T_m is exact
    invariant = ~(jnp.isfinite(alpha) & jnp.isfinite(beta) & jnp.isfinite(delta)) | (
        jnp.minimum(jnp.abs(delta), jnp.abs(w_hat) / jnp.abs(w)) <= invariant_tol * norm
    )
    if span is not None:
        invariant |= _get_exact(recurrence, alpha, beta * delta, span)
    stop = invariant
    first = jnp.where(stop.any(), jnp.argmax(stop), steps)
    kept = jnp.arange(steps) < first
    # <w_hat, v_hat> = beta delta is a sum of terms up to magnitude, so has a
    # relative error of eps magnitude / |beta delta|
    roundoff = jnp.where(
        kept, float(np.finfo(float).eps) * jnp.abs(magnitude) / jnp.abs(beta * delta), 0
    )
    m = recurrence.steps
    return _Recurrence(
        vectors=vectors,
        alpha=jax.lax.dynamic_update_slice(
            recurrence.alpha, jnp.where(jnp.arange(steps) <= first, alpha, 0), (m,)
        ),
        coupling=jax.lax.dynamic_update_slice(
            recurrence.coupling, jnp.where(kept, beta * delta, 0), (m,)
        ),
        steps=m + jnp.where(stop.any(), first + 1, steps),
        invariant=stop.any() & invariant[jnp.minimum(first, steps - 1)],
        roundoff=recurrence.roundoff + roundoff.sum(),
    )


@partial(jax.jit, static_argnames=("max_steps",))
def _transfer_loop(  # ruff:ignore[too-many-arguments]
    eigen: EigenLiouvillian,
    start: jax.Array,
    measurement: jax.Array,
    shift: jax.Array,
    tolerance: jax.Array,
    *,
    max_steps: int,
) -> tuple[jax.Array, ...]:
    """Run the recurrence of `_get_transfer` on the device until its value agrees over 2 blocks, the space is invariant, or max_steps; get the scale, steps, whether it is invariant or agreed, the value and the tolerance reached."""
    measurement /= (eigen.rates - shift).conj()
    scale = jnp.vdot(measurement, start)

    def proceed(state: tuple) -> jax.Array:
        recurrence, _progress, _last, agreed, _value = state
        return (
            ~recurrence.stopped
            # The successive blocks over which a result must agree to within its tolerance.
            #
            # With one, the change of F_m over a block stopped H, Li and Na on Cu(111)
            # in 1D and 2D (15 cases, stop 1e-4, 1e-6 and 1e-8, replayed from stored
            # coefficients) with an error of up to 1.4 stop (sodium in 1D at 0.3 |G|,
            # 1e-8); with two, of up to 0.35 stop, for one block more.
            & (agreed < 2)  # ruff:ignore[magic-value-comparison]
            & (recurrence.steps < max_steps)
        )

    def block(state: tuple) -> tuple:
        recurrence, progress, last, agreed, _value = state
        recurrence = _take(
            eigen,
            recurrence,
            shift,
            jnp.asarray(1.0),
            steps=_TRANSFER_BLOCK,
            preconditioned=True,
        )
        value = (
            scale
            * continued_fraction(
                recurrence.alpha,
                recurrence.coupling,
                recurrence.steps,
                jnp.zeros(1, complex),
            )[0]
        )
        progress = dataclasses.replace(
            progress,
            # The accuracy, relative to |F(0)| (or to the transform), above which convergence that has stalled is not round off.
            #
            # The two-sided recurrence has a floor in finite precision: over the 15
            # benchmark cases, 800 steps changed F_m by at least 3e-16 (MSD) to 1.7e-9
            # (H on Cu(111) in 2D at 0.05 |G|) per block. Asked for less than its
            # floor, the recurrence stops once its error has not halved over 4
            # evaluations below this, with a warning of the accuracy reached.
            floor=(1e-8) * jnp.abs(value),
            precision=recurrence.roundoff * jnp.abs(value),
        )
        compared = jnp.isfinite(last) & ~recurrence.invariant
        change = jnp.abs(value - last)
        progress = progress.append(change, where=compared)
        agreed = jnp.where(compared & (change <= progress.reached), agreed + 1, 0)
        return recurrence, progress, value, agreed, value

    recurrence, progress, _, agreed, value = jax.lax.while_loop(
        proceed,
        block,
        (
            _Recurrence.start(start, measurement, scale, max_steps),
            _Progress.start(tolerance, 0.0, max_steps),
            jnp.asarray(np.inf + 0j),
            jnp.asarray(0),
            jnp.asarray(0j),
        ),
    )
    return (
        scale,
        recurrence.steps,
        recurrence.invariant,
        agreed >= 2,  # ruff:ignore[magic-value-comparison]
        value,
        progress.reached,
    )


def _get_transfer(
    eigen: EigenLiouvillian,
    start: jax.Array,
    measurement: jax.Array,
    s: float,
    tolerance: float,
) -> tuple[complex, int]:
    """Get <measurement, (s - L)^-1 start> to an absolute tolerance, and the applications of L.

    This is the Laplace transform at s of the measurement of exp(L t) start.
    It is the same two-sided Lanczos recurrence, on A = (L - s) M,
    preconditioned on the right by the exact inverse M of the shifted no-jump
    part: <g, (s - L)^-1 X> = -<M^dagger g, A^-1 X>, about
    -scale e_1^T T_m^-1 e_1, a continued fraction. This is the estimate of BiCG for a bilinear
    form, whose error is quadratic in the residuals (Strakos and Tichy, SIAM
    J. Sci. Comput. 33, 565 (2011)): over H, Li and Na on Cu(111) in 1D and
    H in 2D at s = 0 (the response of D), it reaches 1e-12 relative in
    66-266 applications of L, where BiCGSTAB needs 133-357 for the
    solution. It stops once two successive blocks change it by less than
    the tolerance, all on the device (`_transfer_loop`).

    Raises
    ------
    _BreakdownError
        If the measurement is orthogonal to the start.
    RuntimeError
        If it does not converge in the most steps (`_get_max_steps`).
    """
    max_steps = _get_max_steps(start)
    scale, steps, invariant, agreed, value, reached = jax.device_get(
        _transfer_loop(
            eigen, start, measurement, complex(s), float(tolerance), max_steps=max_steps
        )
    )
    if scale == 0:
        raise _BreakdownError
    if not (invariant or agreed):
        msg = f"The transfer function did not converge in {max_steps} Lanczos steps"
        raise RuntimeError(msg)
    if agreed:
        _warn("The transfer function", float(reached), tolerance)
    return complex(value), 2 * int(steps)


def get_measurement(eigen: EigenLiouvillian, observable: jax.Array) -> jax.Array:
    """Get g with <O, X> = <g, Y> for a state X = A Y B^dagger in the eigenvectors of K: g = A^dagger O B."""
    return (
        eigen.ket_vectors.conj().swapaxes(-1, -2)
        @ observable
        @ eigen.bra_vectors_dagger.conj().swapaxes(-1, -2)
    )


@dataclass(frozen=True, kw_only=True)
class _Evolution:
    """A measurement of exp(L t) X_0 at the times, and how it was found."""

    values: np.ndarray[Any, np.dtype[np.complex128]]
    applications: dict[str, int]
    """The applications of L and of L^dagger: for the evolution (lanczos), and for the transfer function at 1 / span (transfer)."""


@jax.tree_util.register_dataclass
@dataclass(frozen=True, kw_only=True)
class _Screen:
    """The screen of the evolution between evaluations (`_advance`): a times the transform of F_m at points s' on lines Re s' = a (`_transforms`), and the agreement of the evaluations so far."""

    transforms: jax.Array
    """(_LINES, len(frequencies)), zero on the lines beyond `lines`."""
    lines: jax.Array
    """The number of lines, -1 before the first block."""
    screen: jax.Array
    """The change of the transforms over the last block, and of the transform at 1 / span from the one found directly."""
    reset: jax.Array
    """Whether a block failed the screen since the last evaluation, which then is not compared with the one before."""
    due: jax.Array
    """The steps before which no evaluation is due."""


def _transforms(
    recurrence: _Recurrence,
    scale: jax.Array,
    decades: jax.Array,
    frequencies: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Get a times the transform of F_m at points s' on lines Re s' = a, from decades[0] = 1 / span to the width of T a decade apart, and the number of lines.

    A change of F_m by e at times near 1 / a changes its transform there by
    up to e / a, so until these change by less than the tolerance, F_m has
    not converged: an O(m) test before the O(m^2) one.
    """
    s = decades[0]
    valid = jnp.arange(recurrence.alpha.shape[0]) < recurrence.steps
    width = jnp.maximum(jnp.where(valid, jnp.abs(recurrence.alpha), 0).max(), s)
    lines = jnp.minimum(jnp.ceil(jnp.log10(width / s) + 1).astype(int), _LINES)
    points = decades[:, None] * (1 + 1j * frequencies[None, :])
    values = scale * continued_fraction(
        recurrence.alpha, recurrence.coupling, recurrence.steps, points.ravel()
    ).reshape(points.shape)
    return jnp.where(
        jnp.arange(_LINES)[:, None] < lines, values * decades[:, None], 0
    ), lines


@partial(jax.jit, static_argnames=("max_steps",))
def _advance(  # ruff:ignore[too-many-arguments]
    eigen: EigenLiouvillian,
    recurrence: _Recurrence,
    screen: _Screen,
    progress: _Progress,
    constants: tuple[jax.Array, ...],
    *,
    max_steps: int,
) -> tuple[_Recurrence, _Screen, _Progress, jax.Array]:
    """Take blocks of the evolution's recurrence on the device until an evaluation is due: the transforms of F_m agree with the last block and at 1 / span with the transfer function, and the steps are at least screen.due; or until the space is invariant, or max_steps. Also get whether an evaluation is due."""
    scale, norm, decades, frequencies, reference = constants

    def proceed(state: tuple) -> jax.Array:
        recurrence, _screen, _progress, due = state
        return ~due & (recurrence.steps < max_steps)

    def block(state: tuple) -> tuple:
        recurrence, screen, progress, _ = state
        recurrence = _take(
            eigen,
            recurrence,
            jnp.asarray(0j),
            norm,
            steps=_BLOCK,
            preconditioned=False,
            span=1 / decades[0],
        )
        progress = dataclasses.replace(
            progress, precision=recurrence.roundoff * jnp.abs(scale)
        )
        current, lines = _transforms(recurrence, scale, decades, frequencies)
        compared = lines == screen.lines
        change = jnp.where(
            compared,
            jnp.maximum(
                jnp.abs(current - screen.transforms).max(),
                jnp.abs(current[0, 0] - decades[0] * reference),
            ),
            jnp.inf,
        )
        # The transient is still changing, or a slow part of the
        # measurement is not found yet
        failed = ~recurrence.stopped & (change > progress.reached)
        progress = progress.append(change, where=failed & compared)
        due = recurrence.stopped | (~failed & (recurrence.steps >= screen.due))
        screen = _Screen(
            transforms=current,
            lines=lines,
            screen=change,
            reset=screen.reset | failed,
            due=screen.due,
        )
        return recurrence, screen, progress, due

    return jax.lax.while_loop(
        proceed, block, (recurrence, screen, progress, jnp.zeros((), bool))
    )


@partial(jax.jit, static_argnames=("chunk",))
def _judge(  # ruff:ignore[too-many-arguments, too-many-positional-arguments, too-many-locals]
    poles: tuple[jax.Array, jax.Array],
    times: jax.Array,
    last: tuple[jax.Array, jax.Array, jax.Array],
    stopped: jax.Array,
    screen: _Screen,
    progress: _Progress,
    constants: tuple[jax.Array, ...],
    *,
    chunk: int,
) -> tuple[jax.Array, _Progress, jax.Array, jax.Array, jax.Array]:
    """Evaluate F_m at the times from its poles, keeping those that decay or grow by less than the tolerance over the span, and judge it.

    Get F_m, the progress with the error of this evaluation, the agreements
    so far and whether they are enough. The error counts how far the poles
    are from T_m itself: their transform against the continued fraction of
    T_m at the points of the screen (`_transforms`).
    """
    rates, residues = poles
    previous, compared, agreed = last
    span, s, reference, decades, frequencies = constants
    tolerance = progress.tolerance
    growth = jnp.abs(residues) * jnp.expm1(jnp.maximum(rates.real, 0) * span)
    stable = growth <= tolerance
    # A dropped pole may grow by exp(1e3) over the span: inf times 0
    kept, decaying = jnp.where(stable, residues, 0), jnp.where(stable, rates, 0)
    values = jax.lax.map(
        lambda part: jnp.exp(part[:, None] * decaying[None, :]) @ kept,
        times.reshape(-1, chunk),
    ).ravel()
    compared &= ~screen.reset
    agreed = jnp.where(screen.reset, 0, agreed)
    # T_m is exact once the space is invariant, so only then need F_m not be
    # compared with the last evaluation
    changed = jnp.where(
        stopped,
        0.0,
        jnp.where(
            compared,
            jnp.abs(values[: previous.shape[0]] - previous).max(initial=0.0),
            jnp.inf,
        ),
    )

    # The poles are as ill conditioned as the weights are large against
    # F(0): for a free particle over a few hops, weights 260 times F(0) left
    # F_m wrong by 2e-5 where T_m itself was right to 1e-10
    def mismatch(line: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        index, a, screened = line
        points = a * (1 + 1j * frequencies)
        return jax.lax.cond(
            index < screen.lines,
            lambda: jnp.abs(
                a * (residues[None, :] / (points[:, None] - rates[None, :])).sum(axis=1)
                - screened
            ).max(),
            lambda: jnp.zeros(()),
        )

    consistency = jax.lax.map(
        mismatch, (jnp.arange(decades.shape[0]), decades, screen.transforms)
    ).max()
    error = jnp.maximum(
        jnp.maximum(
            jnp.maximum(changed, consistency),
            jnp.abs(jnp.where(stable, residues / (s - rates), 0).sum() - reference) * s,
        ),
        jnp.where(stable, 0, jnp.abs(residues)).sum(),
    )
    progress = progress.append(jnp.maximum(error, jnp.where(stopped, 0, screen.screen)))
    agreed = jnp.where(error <= progress.reached, agreed + 1, 0)
    done = agreed >= jnp.where(stopped, 1, 2)
    return values, progress, agreed, done, error


@partial(jax.jit, static_argnames=("max_steps", "count"))
def _begin(  # ruff:ignore[too-many-arguments, too-many-positional-arguments]
    eigen: EigenLiouvillian,
    start: jax.Array,
    measurement: jax.Array,
    steady: jax.Array,
    tolerance: jax.Array,
    floor: jax.Array,
    *,
    max_steps: int,
    count: int,
) -> tuple:
    """Get the plateau <measurement, steady>, the scale <measurement, start>, the largest rate of N, and the recurrence, screen, progress and last evaluation (of count times) that `_evolve` starts from."""
    scale = jnp.vdot(measurement, start)
    screen = _Screen(
        transforms=jnp.zeros((_LINES, 2 * _FREQUENCIES + 1), complex),
        lines=jnp.asarray(-1, int),
        screen=jnp.asarray(np.inf, float),
        reset=jnp.zeros((), bool),
        due=jnp.zeros((), int),
    )
    return (
        jnp.vdot(measurement, steady),
        scale,
        jnp.abs(eigen.rates).max(),
        _Recurrence.start(start, measurement, scale, max_steps),
        screen,
        _Progress.start(tolerance, floor, max_steps),
        (jnp.zeros(count, complex), jnp.zeros((), bool), jnp.zeros((), int)),
    )


def _evolve(  # ruff:ignore[too-many-arguments, too-many-positional-arguments, too-many-locals]
    eigen: EigenLiouvillian,
    start: jax.Array,
    measurement: jax.Array,
    times: np.ndarray[Any, np.dtype[np.float64]],
    tolerance: float,
    stop: float,
    steady: jax.Array,
) -> _Evolution:
    """Get <measurement, exp(L t) (start + steady)> at the times to an absolute tolerance, which is stop relative (`get_reduced_evolution`), for steady a zero mode of L.

    The blocks of the recurrence and the screen between evaluations run on
    the device (`_advance`); the host reads the steps and flags once per
    evaluation, which finds the poles of T_m by LAPACK (`get_poles`), and
    once more for its verdict (`_judge`).

    Raises
    ------
    _BreakdownError
        If the measurement is orthogonal to the start (F(0) = 0).
    RuntimeError
        If either does not converge in the most steps (`_get_max_steps`).
    """
    # The accuracy of the transfer function at 1 / span, in units of the tolerance it is compared to.
    transfer_tol = 0.1
    # The fraction of the steps so far, 1 / spread, below which two evaluations of F_m are not apart (`_evolve`).
    #
    # An evaluation finds the poles of T_m, O(m^2): about 1 s at m = 1,500. Up to
    # m = 800 (every benchmark case) the evaluations stay a block apart.
    spread = 16
    span = float(times.max())
    s = 1 / span
    max_steps = _get_max_steps(start)
    initial, scale, norm, recurrence, screen, progress, last = _begin(
        eigen,
        start,
        measurement,
        steady,
        tolerance,
        (1e-8) * tolerance / stop,
        max_steps=max_steps,
        count=len(times),
    )
    plateau, first = (complex(x) for x in jax.device_get((initial, scale)))
    accuracy = transfer_tol * tolerance / s
    reference, transfer_applications = _get_transfer(
        eigen, start, measurement, s, accuracy
    )
    if plateau != 0:
        # The transform of the plateau's error, (s - L)^-1 rho - rho / s =
        # (s - L)^-1 L rho / s, from the residual of the steady state: so it
        # counts in the comparison with the transform of F_m. Not from start
        # + steady at once: the steady state (weight 0.2 / s) swamped the
        # rest, and for H on Cu(111) in 2D at 1 |G| over 1.8 ns the transform
        # came out 3e-4 / s wrong, so that F_m never agreed with it.
        residual = apply_eigen(eigen, steady, jnp.asarray(0j))
        drift, applications = _get_transfer(
            eigen, residual, measurement, s, accuracy * s
        )
        reference += drift / s
        transfer_applications += applications
    if first == 0:
        raise _BreakdownError
    frequencies = np.concatenate([[0.0], np.geomspace(1, 10**3, _FREQUENCIES)])
    constants = (
        scale,
        norm,
        jnp.asarray(s * 10.0 ** np.arange(_LINES)),
        jnp.asarray(np.concatenate([frequencies, -frequencies[1:]])),
        jnp.asarray(reference),
    )
    while True:
        recurrence, screen, progress, due = _advance(
            eigen, recurrence, screen, progress, constants, max_steps=max_steps
        )
        steps, stopped, due = jax.device_get(
            (recurrence.steps, recurrence.stopped, due)
        )
        if not due:
            msg = f"The evolution did not converge in {max_steps} Lanczos steps"
            raise RuntimeError(msg)
        steps = int(steps)
        if stopped:
            # The space is invariant: T_m is exact, and F_m is F
            exact = _get_exact_values(
                recurrence.alpha, recurrence.coupling, steps, times
            )
            return _Evolution(
                values=plateau + first * exact,
                applications={"lanczos": 2 * steps, "transfer": transfer_applications},
            )
        rates, weights = get_poles(recurrence.alpha, recurrence.coupling, steps)
        residues = scale * weights
        chunk = max(1, min(len(times), 2**22 // len(rates)))
        values, progress, agreed, done, _error = _judge(
            (rates, residues),
            jnp.asarray(np.concatenate([times, np.zeros(-len(times) % chunk)])),
            last,
            recurrence.stopped,
            screen,
            progress,
            (
                jnp.asarray(span),
                jnp.asarray(s),
                jnp.asarray(reference),
                *constants[2:4],
            ),
            chunk=chunk,
        )
        last = (values[: len(times)], jnp.ones((), bool), agreed)
        # Evaluations O(m^2) at least m / spread steps apart, so that their
        # cost is at most about 6 times that of the last
        screen = dataclasses.replace(
            screen,
            reset=jnp.zeros((), bool),
            due=jnp.asarray(
                steps + max(_BLOCK, steps // spread // _BLOCK * _BLOCK), int
            ),
        )
        if jax.device_get(done):
            _warn("The evolution", float(_get_reached(progress)), tolerance)
            return _Evolution(
                values=plateau + np.asarray(values[: len(times)]),
                applications={
                    "lanczos": 2 * steps,
                    "transfer": transfer_applications,
                },
            )
        if steps >= max_steps:
            msg = f"The evolution did not converge in {max_steps} Lanczos steps"
            raise RuntimeError(msg)


@jax.jit
def _prepare(
    eigen: EigenLiouvillian,
    initial: jax.Array,
    observable: jax.Array,
    steady_state: jax.Array | None,
) -> tuple[jax.Array, ...]:
    """Get the start X_0 - c rho, the measurement and c rho in the eigenvectors of K (`get_reduced_evolution`), F(0) and the largest it could be."""
    steady = jnp.zeros_like(initial)
    if steady_state is not None:
        steady = steady_state * (_trace(initial) / _trace(steady_state))
    start, steady = to_eigen(eigen, initial - steady), to_eigen(eigen, steady)
    measurement = get_measurement(eigen, observable)
    return (
        start,
        measurement,
        steady,
        jnp.vdot(measurement, start + steady),
        jnp.linalg.norm(measurement) * jnp.linalg.norm(start + steady),
    )


def _get_exact_values(
    alpha: jax.Array,
    coupling: jax.Array,
    steps: int,
    times: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.complex128]]:
    """Get F_m(t) / F(0) = e_1^T exp(T_m t) e_1 at the times, from T_m itself rather than its poles.

    Once the space is invariant T_m is exact, but its poles can still be ill
    conditioned: for a free particle at 0.2 ps^-1 their weights were so
    large against F(0) that their sum failed its check against the
    continued fraction, and the evolution raised. exp(T_m t) e_1 of the
    symmetric form of the tridiagonal (similar to T_m by a diagonal matrix
    whose first entry is one), by the scaled Taylor method of Al-Mohy and
    Higham, needs no eigenvectors. It costs O(m |T_m| t) at each time.
    """
    a = np.asarray(alpha)[:steps].astype(complex)
    off = np.sqrt(np.asarray(coupling)[: steps - 1].astype(complex))
    tridiagonal = scipy.sparse.diags_array(
        [off, a, off], offsets=[-1, 0, 1], format="csr"
    )
    first = np.zeros(steps, complex)
    first[0] = 1
    return np.array(
        [scipy.sparse.linalg.expm_multiply(t * tridiagonal, first)[0] for t in times]
    )


def get_reduced_evolution(  # ruff:ignore[too-many-arguments]
    eigen: EigenLiouvillian,
    initial: jax.Array,
    observable: jax.Array,
    times: np.ndarray[Any, np.dtype[np.float64]],
    *,
    config: EvolutionConfig,
    steady_state: jax.Array | None = None,
) -> _Evolution:
    """Get <O, exp(L t) initial> = sum(conj(O) * X(t)) at the times (from zero), by two-sided Lanczos (Pade via Lanczos, PVL).

    L is given in the eigenvectors of K (`get_eigen_liouvillian`), and
    initial and the observable O in the bands.
    The two-sided Lanczos recurrence from X_0 and the measurement g, with
    one application of L and one of L^dagger per step and no basis kept,
    gives a tridiagonal T_m whose poles lambda_j and residues r_j match the
    first 2m moments <g, L^k X_0> (Feldmann and Freund, IEEE Trans. CAD 14,
    639 (1995)), and F_m(t) = sum_j r_j exp(lambda_j t) at any time. The
    poles are those the measurement sees, so its slow modes are among them,
    found without a search.

    The error at every time is controlled by two tests against
    config.stop |F(0)|:

    - F_m at the times changes by less than it over each of two blocks of
      _BLOCK steps. This resolves the transient, which converges first.
    - The Laplace transform of F_m at s = 1 / span agrees with the
      transform found directly (`_get_transfer`) to within it / s. A slow
      mode that the recurrence has not found yet leaves F_m unchanged from
      block to block, but not its transform: one of weight c and rate up to
      1 / span changes it by about c span. For hydrogen on Cu(111) in 2D at
      0.3 |G|, the exchange mode (0.010 / ps, weight 1e-3) is found only
      after 350 steps, and the change of F_m alone stops after 175-250
      steps with an error of 1.1e-3 when asked for 1e-4.

    Over a span short against 1 / |T| (a free particle over a few hops),
    T_m is exact to round off after a few steps, and the recurrence stops
    there as on an invariant space (`_get_exact`): its next steps, past the
    moments it can still resolve, would only make T_m ill conditioned.

    Each evaluation also counts how far its poles are from T_m itself
    (`_judge`): where they are ill conditioned (weights much larger than
    F(0), as for a free particle), the poles found in O(m^2) can be wrong
    while T_m is right, and F_m is then not accepted on them.

    Poles with Re lambda > 0 are spurious (L has no growing mode): they are
    dropped, and their weight must be below the tolerance. A pole that grows
    by less than a factor 1 + stop over the span is kept.

    The recurrence has an accuracy floor in finite precision, from 1e-16 to
    2e-9 of |F(0)| on the benchmark: asked for less, it stops once its error
    has stalled below 1e-8, with a warning of what it reached. The
    floor is estimated as it goes, as eps times the cancellation in the
    inner products <w, v> summed over the steps (`_Lanczos.roundoff`): it
    is 1e-10 to 1e-9 on the benchmark, but at 4 |G| for hydrogen on
    Cu(111) in 1D, where the ISF falls by 4 decades at once, the
    cancellation reaches 1e9 and the estimate 2.0e-5, against an error of
    2.2e-5 from the reference: the tolerance is raised to it, with a
    warning.

    If L preserves the trace, it has the steady state rho as an exact zero
    mode, whose rate the recurrence fixes only to about eps |L|: over a span
    of 168 to 1.4e6 (3 m_H at 10 / ps, Li at 12 k_B T) that misses the
    plateau by 1.5e-6 relative, above the stop, forever. So the evolution
    is of X_0 - c rho with c = Tr X_0 / Tr rho, which has no zero mode, and
    the plateau c <O, rho> is added: exact, as Tr exp(L t) X = Tr X. The
    transfer function of c rho is found too, so that an error of the steady
    state counts in the comparison with the transform of F_m.

    A measurement orthogonal to X_0 (F(0) = 0) breaks the recurrence down
    at its start, and is cured by splitting the measurement,
    g = (g + h) - h for a fixed random h.

    Raises
    ------
    RuntimeError
        If a split measurement is orthogonal to the start too, or a
        recurrence does not converge in the most steps (`_get_max_steps`).
    """
    # The seed of the vector that splits a measurement orthogonal to the start.
    split_seed = 2026
    times = np.asarray(times, dtype=np.float64)
    start, measurement, steady, first, size = _prepare(
        eigen, initial, observable, steady_state
    )
    first, size = complex(first), float(size)
    if times.max(initial=0.0) <= 0:
        return _Evolution(
            values=np.full(len(times), first),
            applications={"lanczos": 0, "transfer": 0},
        )
    # Relative to |F(0)|, or if the measurement does not see X_0 at t = 0, to
    # the largest it could be
    tolerance = config.stop * (abs(first) if abs(first) > 1e-12 * size else size)
    try:
        return _evolve(eigen, start, measurement, times, tolerance, config.stop, steady)
    except _BreakdownError:
        pass
    rng = np.random.default_rng(split_seed)
    split = jnp.asarray(
        rng.standard_normal(start.shape) + 1j * rng.standard_normal(start.shape)
    )
    split *= jnp.linalg.norm(measurement) / jnp.linalg.norm(split)
    try:
        both = _evolve(
            eigen, start, measurement + split, times, tolerance / 2, config.stop, steady
        )
        alone = _evolve(eigen, start, split, times, tolerance / 2, config.stop, steady)
    except _BreakdownError as error:
        msg = "The measurement is orthogonal to the start, also when split"
        raise RuntimeError(msg) from error
    return _Evolution(
        values=both.values - alone.values,
        applications={
            key: both.applications[key] + alone.applications[key]
            for key in both.applications
        },
    )
