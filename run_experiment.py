#!/usr/bin/env python3
"""Continuous explanation-planning experiment for the robot-librarian scenario.

1. Defines a population of explainee types over the continuous attribute
   space (detail level, duration).
2. Runs the hybrid symbolic-numeric critical-point solver on the population
   utility surface and classifies every critical point (the saddle between
   user-type modes is the signature that one generic style cannot fit all).
3. Runs the Monte Carlo interaction experiment: Bayesian-personalized
   explanations vs. the single generic style, reporting the interaction
   count N* at which personalization pulls ahead.

Outputs land in results/ (plots + a text report).
"""

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from explanation_model import (
    CriticalPointSolver,
    ExperimentConfig,
    Population,
    UserType,
    run_experiment,
)
from explanation_model.preferences import attribute_symbols

RESULTS = pathlib.Path(__file__).parent / "results"


def librarian_population() -> Population:
    """Explainee types for the robot-librarian scenario of the paper.

    Axes: detail level (0 = poor/concise, 1 = rich), duration (0 = short, 1 = long).
    In this continuous relaxation a user's Bernoulli preference parameters
    from the discrete model translate to an ideal point (e.g. RICH=0.3,
    LONG=0.8 would map to a point near (0.3, 0.8)). The three types below
    are an illustrative population for the librarian scenario, not a
    transcription of the paper's single human_1.
    """
    return Population(types=[
        # first-time visitor: wants rich, long explanations
        UserType("novice_visitor", mu=[0.80, 0.75], sigma=[0.035, 0.045], weight=0.45),
        # staff member in a hurry: concise and short
        UserType("staff_expert", mu=[0.20, 0.15], sigma=[0.030, 0.030], weight=0.40),
        # regular visitor: moderate detail, fairly short
        UserType("regular_visitor", mu=[0.55, 0.30], sigma=[0.050, 0.040], weight=0.15),
    ])


def analyze_surface(population: Population, report: list[str]):
    variables = attribute_symbols(population.dim)
    surface = population.symbolic_mixture(variables)
    solver = CriticalPointSolver(surface, variables)

    report.append("Critical points of the population utility surface")
    report.append("(axes: detail level, duration; classified via Hessian eigenvalues,")
    report.append(" cross-checked against the closed-form 2D second-derivative test)")
    points = solver.find()
    for p in points:
        report.append(f"  {p}")

    saddles = [p for p in points if p.kind == "saddle"]
    maxima = [p for p in points if p.kind == "maximum"]
    if len(maxima) > 1 and saddles:
        report.append(
            f"  -> {len(maxima)} separate maxima with a saddle between them: "
            "the population is multimodal, so a single generic explanation "
            "style is a compromise and personalization must pull ahead."
        )
    generic = solver.global_maximum()
    report.append(f"  generic style (population argmax): "
                  f"detail={generic.x[0]:.3f}, duration={generic.x[1]:.3f} "
                  f"(population utility {generic.value:.4f})")
    return solver, points, generic


def plot_surface(solver, points, generic, population, path):
    g = np.linspace(0, 1, 200)
    xx, yy = np.meshgrid(g, g)
    zz = np.vectorize(lambda a, b: solver.value(np.array([a, b])))(xx, yy)

    fig, ax = plt.subplots(figsize=(7, 6))
    cs = ax.contourf(xx, yy, zz, levels=30, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="expected population satisfaction")
    markers = {"maximum": ("^", "white"), "saddle": ("x", "red"),
               "minimum": ("v", "orange"), "degenerate": ("s", "gray")}
    for p in points:
        m, c = markers.get(p.kind, ("o", "black"))
        ax.plot(*p.x, marker=m, color=c, markersize=11, mew=2, linestyle="none",
                label=p.kind)
    ax.plot(*generic.x, marker="*", color="gold", markersize=18, mec="black",
            linestyle="none", label="generic style")
    for t in population.types:
        ax.annotate(t.name, t.mu, textcoords="offset points", xytext=(6, 6),
                    color="white", fontsize=9)
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc="upper left", framealpha=0.9)
    ax.set_xlabel("detail level (poor → rich)")
    ax.set_ylabel("duration (short → long)")
    ax.set_title("Population utility surface with classified critical points")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curves(results, n_interactions, path):
    """results: {label: ExperimentResult} — one curve per feedback mode."""
    n = np.arange(1, n_interactions + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    colors = {"rating feedback": "tab:blue", "binary feedback": "tab:green"}
    # All runs share the same seed and episode count, hence the same
    # explainees and the same generic curve; draw it once.
    generic_drawn = False
    for label, result in results.items():
        c = colors.get(label)
        ax1.plot(n, result.mean_personalized, "o-", color=c,
                 label=f"personalized, {label}"
                       + (f" (N*={result.crossing_n})" if result.crossing_n else ""))
        if not generic_drawn:
            ax1.plot(n, result.mean_generic, "s--", color="tab:orange",
                     label="generic style")
            generic_drawn = True
        ax2.plot(n, result.mode_distance, "o-", color=c, label=label)
    ax1.set_xlabel("interaction n")
    ax1.set_ylabel("mean true-user satisfaction")
    ax1.set_title("Personalized vs. generic explanations")
    ax1.legend()

    ax2.set_xlabel("interaction n")
    ax2.set_ylabel("‖x_personalized − x_generic‖")
    ax2.set_title("Detachment of the personalized optimum\nfrom the generic style")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    report: list[str] = []

    population = librarian_population()
    report.append("Explainee population (librarian scenario)")
    for t, w in zip(population.types, population.weights):
        report.append(f"  {t.name:>16}: ideal detail={t.mu[0]:.2f}, "
                      f"duration={t.mu[1]:.2f}, share={w:.2f}")
    report.append("")

    solver, points, generic = analyze_surface(population, report)
    plot_surface(solver, points, generic, population,
                 RESULTS / "population_surface.png")

    n_interactions, n_episodes = 15, 300
    results = {}
    for label, feedback in [("rating feedback", "rating"),
                            ("binary feedback", "binary")]:
        config = ExperimentConfig(n_interactions=n_interactions,
                                  n_episodes=n_episodes,
                                  noise_std=0.15, feedback=feedback, seed=0)
        results[label] = run_experiment(population, generic.x, config)
    plot_learning_curves(results, n_interactions,
                         RESULTS / "personalization_curve.png")

    report.append("")
    report.append(f"Monte Carlo experiment ({n_episodes} episodes, "
                  f"{n_interactions} interactions per explainee)")
    for label, result in results.items():
        report.append(f"  [{label}]")
        report.append(f"    mean satisfaction, generic style     : "
                      f"{result.mean_generic.mean():.4f}")
        report.append(f"    mean satisfaction, personalized final: "
                      f"{result.mean_personalized[-1]:.4f}")
        if result.crossing_n is not None:
            report.append(f"    N* (first interaction personalized > generic): "
                          f"{result.crossing_n}")
        if result.sustained_n is not None:
            report.append(f"    sustained ahead from interaction: "
                          f"{result.sustained_n}")
        if result.n90 is not None:
            report.append(f"    interactions to 90% of the personalization "
                          f"gain: {result.n90}")
    report.append("")
    report.append(f"Plots: {RESULTS / 'population_surface.png'}")
    report.append(f"       {RESULTS / 'personalization_curve.png'}")

    text = "\n".join(report)
    (RESULTS / "report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
