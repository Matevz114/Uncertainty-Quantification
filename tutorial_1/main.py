import time

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from oscillator import Oscillator


def plot_solutions(
    ax: plt.Axes,
    t_grid: npt.NDArray[np.float64],
    solutions: dict[str, npt.NDArray[np.float64]],
):
    for label, solution in solutions.items():
        ax.plot(t_grid, solution, linestyle="--", label=label)
    ax.set_xlabel("t")
    ax.set_ylabel("y(t)")
    ax.legend()


def get_grid(dt: float, t_max: float) -> npt.NDArray[np.float64]:
    # TODO: replace the following line and generate a grid.
    #grid = np.array([0])
    n = int(np.floor(t_max / dt))
    grid = np.linspace(0, t_max, n+1)
    return grid


def run_methods(
    oscillator: Oscillator,
    methods: tuple[str, str],
    y0: float,
    y1: float,
    t_grid: npt.NDArray[np.float64],
):
    solutions = dict()
    for method in methods:
        start = time.perf_counter()
        # TODO: replace the following line and compute the solution.
        #solution = np.zeros_like(t_grid)
        solution = oscillator.discretize(method, y0, y1, t_grid)
        finish = time.perf_counter()
        print(f"\t{method=} took {finish - start}s.")
        solutions[method] = solution
    return solutions


if __name__ == "__main__":
    # Define the oscillator according to the problem statement.
    oscillator = Oscillator(c=0.5, k=2.0, f=0.5, omega=1.05)
    y0 = 0.5
    y1 = 0.0

    # Set the time domain.
    dts = [0.5, 0.1, 0.05, 0.01]
    t_max = 20.0

    # Run the methods.
    methods = ["euler", "odeint"]
    solutions = dict()
    t_grids = dict()
    for dt in dts:
        t_grid = get_grid(dt, t_max)
        print(f"{dt=}")
        solutions[dt] = run_methods(oscillator, methods, y0, y1, t_grid)
        t_grids[dt] = t_grid

    # Plot the results.
    fig, axes = plt.subplots(len(dts), figsize=(6, 4 * len(dts)))
    for ax, dt in zip(axes, dts):
        plot_solutions(ax, t_grids[dt], solutions[dt])
        ax.set_title(f"{dt=}")
    fig.tight_layout()
    fig.savefig("tutorial_1.png")
