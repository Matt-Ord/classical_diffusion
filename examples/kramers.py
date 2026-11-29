"""The ISF and mean square displacement of lithium on Cu(111) in 1D, from the Kramers equation, against Langevin trajectories."""

from pathlib import Path

import jax
import numpy as np

from classical_diffusion.analysis import get_isf, get_mean_square, plot_isf
from classical_diffusion.kramers import solve_isf, solve_rms
from classical_diffusion.langevin import (
    LITHIUM_COPPER_SYSTEM_1D,
    FixedStep,
    solve_ensemble,
)
from classical_diffusion.plot import get_fancy_figure
from classical_diffusion.simulation import TimeSpan
from classical_diffusion.util import cache_base_path


def _plot_isf() -> None:
    """Plot the ISF at a quarter of the first reciprocal lattice vector, over 20 friction times."""
    system = LITHIUM_COPPER_SYSTEM_1D
    time_span = TimeSpan(t_end=20 / system.gamma, n_steps=400)
    delta_k = (0.25 * 2 * np.pi / system.delta_x,)
    trajectories = solve_ensemble(
        system, time_span, n_samples=2000, step_config=FixedStep(step_size=0.05)
    )

    fig, ax = get_fancy_figure()
    _, ax, kramers, _ = plot_isf(solve_isf(system, delta_k, time_span), ax=ax)
    kramers.set_label("Kramers")
    _, ax, langevin, _ = plot_isf(get_isf(trajectories, delta_k), ax=ax)
    langevin.set_label("Langevin")
    ax.legend()
    fig.savefig("examples/kramers.isf.pdf")


def _plot_msd() -> None:
    """Plot the mean square displacement over 20 friction times."""
    system = LITHIUM_COPPER_SYSTEM_1D
    time_span = TimeSpan(t_end=20 / system.gamma, n_steps=400)
    # The trajectories run to twice as long, so that every lag averages many
    # time origins
    trajectories = solve_ensemble(
        system,
        TimeSpan(t_end=2 * time_span.t_end, n_steps=2 * time_span.n_steps),
        n_samples=500,
        step_config=FixedStep(step_size=0.05),
    )
    langevin = get_mean_square(trajectories)
    shown = langevin.times <= time_span.t_end
    assert langevin.error is not None

    fig, ax = get_fancy_figure()
    (line,) = ax.plot(time_span.times, solve_rms(system, time_span).mean_square)
    line.set_label("Kramers")
    (line,) = ax.plot(langevin.times[shown], langevin.mean_square[shown])
    line.set_label("Langevin")
    fill = ax.fill_between(
        langevin.times[shown],
        (langevin.mean_square - langevin.error)[shown],
        (langevin.mean_square + langevin.error)[shown],
        alpha=0.3,
    )
    fill.set_color(line.get_color())
    ax.set_xlabel("Time / s")
    ax.set_ylabel(r"$\langle (x(t) - x(0))^2 \rangle$ / m$^2$")
    ax.set_xlim(0, time_span.t_end)
    ax.set_ylim(0, None)
    ax.legend()
    fig.savefig("examples/kramers.msd.pdf")


if __name__ == "__main__":
    # The tolerances of the Kramers solvers need 64 bit floats
    jax.config.update("jax_enable_x64", True)  # ruff: ignore[boolean-positional-value-in-call]
    with cache_base_path(Path("./examples/data")):
        _plot_isf()
        _plot_msd()
