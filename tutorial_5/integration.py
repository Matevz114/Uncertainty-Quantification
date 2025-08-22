from typing import Callable

import chaospy as cp
import numpy as np
import numpy.typing as npt

from numpy.polynomial.legendre import Legendre
from numpy.polynomial import Polynomial

from scipy.interpolate import lagrange

from numpy.polynomial.hermite import Hermite
from numpy.polynomial.hermite import hermgauss



class GaussianQuadrature:
    grid: npt.NDArray
    weights: npt.NDArray

    def __init__(self, distr, N: int):
        # TODO: generate the Gaussian quadrature nodes and weights.
        # ================================================================
        if distr == "uniform":
            basis = [Legendre.basis(n, [0,1]) for n in range(N+1)]
            self.nodes = Legendre.roots(basis[-1])

            nodes = self.nodes
            y = np.zeros_like(nodes)

            self.weights = []

            for i in range(len(nodes)):
                y[i] = 1.0
                Li = lagrange(nodes, y)
                y[i] = 0
                Li = Polynomial(Li.coefficients[::-1])
                integral = Li.integ()
                self.weights.append(integral(1.0) - integral(0.0))
            
        elif distr == "normal":
            nodes, weights = hermgauss(N)

            self.nodes = nodes * np.sqrt(2)
            self.weights = weights / np.sqrt(np.pi)

                    
        self.weights = np.array(self.weights)

        # ================================================================

    def integrate(self, f: Callable[[npt.NDArray], npt.NDArray]) -> float:
        # TODO: implement the Gaussian quadrature integration.
        # ================================================================
        output = sum(f(self.nodes) * self.weights)
        # ================================================================
        return output
