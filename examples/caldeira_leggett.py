"""The quantum (Caldeira-Leggett) ISF, mean square displacement and diffusion constant in 1D, against classical Langevin trajectories and the Kramers equation."""

# cspell: ignore mathrm xscale yscale
from pathlib import Path

import jax
import numpy as np

from classical_diffusion import caldeira_leggett, kramers
from classical_diffusion.analysis import get_isf, get_mean_square, plot_isf
from classical_diffusion.langevin import (
    HYDROGEN_COPPER_SYSTEM_1D,
    LITHIUM_COPPER_SYSTEM_1D,
    SODIUM_COPPER_SYSTEM_1D,
    CosineSystem1D,
    FixedStep,
    solve_ensemble,
)
from classical_diffusion.plot import get_fancy_figure
from classical_diffusion.simulation import TimeSpan
from classical_diffusion.util import cache_base_path


def _with_mass(system: CosineSystem1D, mass: float) -> CosineSystem1D:
    """Get the system with another mass, at the same potential, temperature and friction."""
    return CosineSystem1D(
        gamma=system.gamma,
        temperature=system.temperature,
        m=mass,
        delta_x=system.delta_x,
        barrier_energy=system.barrier_energy,
    )


def _plot_isf(system: CosineSystem1D, name: str) -> None:
    """Plot the quantum ISF at 0.4 of the first reciprocal lattice vector against that of Langevin trajectories, over 10 friction times."""
    time_span = TimeSpan(t_end=10 / system.gamma, n_steps=200)
    delta_k = (0.4 * 2 * np.pi / system.delta_x,)
    trajectories = solve_ensemble(
        system, time_span, n_samples=1000, step_config=FixedStep(step_size=0.05)
    )

    fig, ax = get_fancy_figure()
    _, ax, quantum, _ = plot_isf(
        caldeira_leggett.solve_isf(system, delta_k, time_span), ax=ax, measure="real"
    )
    quantum.set_label("Caldeira-Leggett")
    _, ax, langevin, _ = plot_isf(get_isf(trajectories, delta_k), ax=ax, measure="real")
    langevin.set_label("Langevin")
    ax.legend()
    fig.savefig(f"examples/caldeira_leggett.isf_{name}.pdf")


def _plot_msd(system: CosineSystem1D, name: str) -> None:
    """Plot the quantum mean square displacement against that of Langevin trajectories, over 10 friction times."""
    time_span = TimeSpan(t_end=10 / system.gamma, n_steps=200)
    # The trajectories run to twice as long, so that every lag averages many
    # time origins
    trajectories = solve_ensemble(
        system,
        TimeSpan(t_end=2 * time_span.t_end, n_steps=20 * time_span.n_steps),
        n_samples=1000,
        step_config=FixedStep(step_size=0.05),
    )
    langevin = get_mean_square(trajectories)
    shown = langevin.times <= time_span.t_end
    assert langevin.error is not None

    fig, ax = get_fancy_figure()
    quantum = caldeira_leggett.solve_rms(system, time_span)
    (line,) = ax.plot(quantum.times, quantum.mean_square)
    line.set_label("Caldeira-Leggett")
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
    fig.savefig(f"examples/caldeira_leggett.msd_{name}.pdf")


def _plot_tunnelling_diffusion() -> None:
    """Plot the quantum and classical D of a particle in the potential of H on Cu(111), at its temperature, as its mass grows, at the friction of Li on Cu(111).

    The quantum D (Caldeira-Leggett) tends to the classical one (Kramers) as
    the mass grows, and exceeds it for light particles, which tunnel through
    the barrier and have a zero point energy in the well. The friction of H
    on Cu(111) itself is above 0.4 k_B T / hbar, where the universal
    Lindblad equation overestimates D (`caldeira_leggett.get_diffusion_constant`).
    """
    hydrogen = HYDROGEN_COPPER_SYSTEM_1D
    factors = np.geomspace(1, 32, 6)
    systems = [
        CosineSystem1D(
            gamma=LITHIUM_COPPER_SYSTEM_1D.gamma,
            temperature=hydrogen.temperature,
            m=factor * hydrogen.m,
            delta_x=hydrogen.delta_x,
            barrier_energy=hydrogen.barrier_energy,
        )
        for factor in factors
    ]
    quantum = [caldeira_leggett.get_diffusion_constant(s) for s in systems]
    classical = [kramers.get_diffusion_constant(s) for s in systems]

    fig, ax = get_fancy_figure()
    (line,) = ax.plot(factors, quantum, marker="o")
    line.set_label("Caldeira-Leggett")
    (line,) = ax.plot(factors, classical, marker="s")
    line.set_label("Kramers")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Mass / mass of H")
    ax.set_ylabel(r"$D$ / m$^2$ s$^{-1}$")
    ax.legend()
    fig.savefig("examples/caldeira_leggett.diffusion_tunnelling.pdf")


if __name__ == "__main__":
    # The tolerances of the master equation need 64 bit floats
    jax.config.update("jax_enable_x64", True)  # ruff: ignore[boolean-positional-value-in-call]
    with cache_base_path(Path("./examples/data")):
        sodium = SODIUM_COPPER_SYSTEM_1D
        # H on the potential of Na: light enough that its ISF differs from the
        # classical one
        light = _with_mass(sodium, HYDROGEN_COPPER_SYSTEM_1D.m)
        _plot_isf(light, "hydrogen")
        _plot_msd(light, "hydrogen")
        # Na is heavy enough to be classical
        _plot_isf(sodium, "sodium")
        _plot_msd(sodium, "sodium")
        _plot_tunnelling_diffusion()
