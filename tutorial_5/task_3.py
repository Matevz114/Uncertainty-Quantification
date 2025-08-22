import chaospy as cp
import numpy as np
import numpy.typing as npt

import matplotlib.pyplot as plt

from integration import GaussianQuadrature

# TODO: set the integrals of f(x) and g(x) computed analytically.
# ====================================================================
INT_F = 0
INT_G = 3
# ====================================================================


def f(x: npt.NDArray) -> npt.NDArray:
    # TODO: compute f(x).
    # ====================================================================
    return x
    # ====================================================================


def g(x: npt.NDArray) -> npt.NDArray:
    # TODO: compute g(x).
    # ====================================================================
    return x**4
    # ====================================================================


if __name__ == "__main__":
    # TODO: define the distribution for generating the quadrature.
    # ====================================================================
    # ====================================================================
    Ns = (1, 2, 3, 4, 5)
    for label, analytical, func, distr in [("f", INT_F, f, "normal"), ("g", INT_G, g, "normal")]:
        print(f"Analytical integral of {label}: {analytical:.5f}")
        print("-" * 30)
        for N in Ns:
            # TODO: run the quadrature and compute the absolute error.
            # ================================================================
            quad = GaussianQuadrature(distr, N)
            integral = quad.integrate(func)
            abs_error = abs(analytical - integral)
            # ================================================================
            print(f"Gaussian quadrature with {N=}:")
            print(f"\tapproximation: {integral:.5f}")
            print(f"\tabsolute error: {abs_error:5f}")
            print()


# Plotting section
x_vals = np.linspace(-5, 5, 500)
functions = [("f", f, INT_F), ("g", g, INT_G)]

for label, func, analytical in functions:
    plt.figure()
    y_vals = func(x_vals)

    # Plot the function
    plt.plot(x_vals, y_vals, label=f"{label}(x)", linewidth=2)

    # Show approximations for increasing N
    for N in [1, 2, 3, 4, 5]:
        quad = GaussianQuadrature("normal", N)
        nodes = quad.nodes
        weights = quad.weights
        integral = quad.integrate(func)

        # Plot quadrature nodes and function values
        plt.scatter(nodes, func(nodes), label=f"N={N}, approx={integral:.3f}", s=40)

    # Plot formatting
    plt.axhline(0, color="black", linestyle="--", linewidth=0.5)
    plt.title(f"{label}(x) and Gaussian Quadrature Approximations")
    plt.xlabel("x")
    plt.ylabel(f"{label}(x)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

plt.show()