import time

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import scipy.special as sp

from interpolation import FirstBarycentricLagrange, StandardLagrange


def f(x: npt.NDArray) -> npt.NDArray:
    # TODO: define the function f(x).
    # ====================================================================
    output = np.sin(10 * x)
    # ====================================================================
    return output


def g(x: npt.NDArray) -> npt.NDArray:
    # TODO: define the function g(x).
    # ====================================================================
    output =  1 / (1 + 25 * (x**2))
    # ====================================================================
    return output


def generate_grid(
    bounds: tuple[float, float], n_nodes: int, grid_type: str = "uniform"
) -> npt.NDArray:
    # TODO: generate the interpoliation grid on [low, high] with N points.
    # ====================================================================
    low, high = bounds
    grid = np.linspace(low, high, n_nodes)
    # ====================================================================
    return grid


def run_interpolation(
    method: str, grid: npt.NDArray, values: npt.NDArray, test_grid: npt.NDArray
) -> npt.NDArray:
    match method:
        case "standard":
            interpolator = StandardLagrange(nodes=grid, values=values)
        case "barycentric":
            interpolator = FirstBarycentricLagrange(nodes=grid, values=values)
        case _:
            raise ValueError(f"Unknown interpolation method: {method}.")

    interpolator.fit()
    start = time.time()
    interpolated_values = interpolator.evaluate(test_grid)
    end = time.time()
    print(
        f"Method '{method}', grid size {len(grid)}: "
        f"interpolation time: {end - start:.5f} seconds"
    )
    return interpolated_values


def plot_interpolation(
    ax: plt.Axes, x: npt.NDArray, func_evals: npt.NDArray, interp_evals: npt.NDArray
):
    ax.plot(x, func_evals, label="target function")
    ax.plot(x, interp_evals, linestyle="--", label="interpolated function")
    ax.set_xlabel("x")


if __name__ == "__main__":
    # TODO: define the parameters of the interpolation.
    # ====================================================================
    bounds = (-1, 1) # (low, high)
    Ns = (4, 8, 12, 16)
    grid_type = "uniform"
    method = "barycentric" # "standard" or "barycentric"
    
    test_N = 100
    test_grid = generate_grid(bounds, test_N, grid_type)
    # ====================================================================

    target_function = f  # f or g
    label = "f" if target_function == f else "g"
    fig, axes = plt.subplots(
        len(Ns), 1, figsize=(8, 4 * len(Ns)), sharex=True, sharey=True
    )
    for ax, N in zip(axes, Ns):
        grid = generate_grid(bounds, N + 1, grid_type)
        func_evals = target_function(grid)
        test_func_evals = target_function(test_grid)
        interpolated_values = run_interpolation(method, grid, func_evals, test_grid)

        ax.scatter(grid, func_evals, label="grid points")
        ax.plot(test_grid, test_func_evals, label="target function")
        ax.plot(
            test_grid,
            interpolated_values,
            linestyle="--",
            label="interpolated function",
        )
        ax.set_xlabel("x")
        ax.set_title(f"N={N}")
    # Only set the legend for the last subplot.
    ax.legend(bbox_to_anchor=(0.5, -0.2), loc="upper center")

    fig.suptitle(
        f"{method.capitalize()} interpolation with {grid_type} grid for {label}\n"
    )
    fig.tight_layout()
    fig.savefig(
    rf"C:\Users\matev\Desktop\Programiranje\Python\AFUQ\tutorial_5\{label}_{method}_{grid_type}.png",
    dpi=300,
    bbox_inches="tight"
)

