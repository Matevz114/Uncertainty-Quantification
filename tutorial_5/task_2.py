import chaospy as cp
import numpy as np
import numpy.typing as npt

from integration import GaussianQuadrature

DEGREE = 7


def f(x: npt.NDArray) -> npt.NDArray:
    # TODO: implement the polynomial function f(x).
    # ====================================================================
    output = 1 + x + x**2 + x**3 + x**4 + x**5 + x**6 + x**7
    # ====================================================================
    return output

def h(x: npt.NDArray) -> npt.NDArray:
    # TODO: implement the polynomial function f(x).
    # ====================================================================
    output = np.sin(x)
    # ====================================================================
    return output


def analytical_integral(low: float = 0, high: float = 1) -> float:
    # TODO: Calculate the analytical integral of f(x).
    # ====================================================================
    output = sum([high**j / j - low**j/j for j in range(1,9)] )
    # ====================================================================
    return output


if __name__ == "__main__":
    low, high = 0, 1
    # TODO: define the distribution for generating the quadrature.
    # ====================================================================
    distr = "uniform"
    # ====================================================================
    Ns = (1, 2, 3, 4, 5)
    analytical = analytical_integral(low, high)
    print(f"Analytical integral: {analytical:.9f}")
    print("-" * 28)
    for N in Ns:
        # TODO: run the quadrature and compute the relative error.
        # ================================================================
        quad = GaussianQuadrature(distr, N)
        integral = quad.integrate(f)
        rel_error = abs(analytical - integral)
        # ================================================================
        print(f"Gaussian quadrature with {N=}:")
        print(f"\tapproximation: {integral:.9f}")
        print(f"\trelative error: {rel_error:9f}")
        print()
