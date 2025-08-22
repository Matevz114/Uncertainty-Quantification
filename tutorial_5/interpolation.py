import abc
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(kw_only=True)
class Interpolator(abc.ABC):
    nodes: npt.NDArray
    values: npt.NDArray

    def __post_init__(self):
        self.fit()

    @abc.abstractmethod
    def fit(self):
        pass

    @abc.abstractmethod
    def evaluate(self, x: npt.NDArray) -> npt.NDArray:
        pass


class StandardLagrange(Interpolator):
    def fit(self):
        pass

    def evaluate(self, x: npt.NDArray) -> npt.NDArray:
        f_val = self.values
        int_pts = self.nodes
        output = []

        for val in x:
            L = []
            for i in range(len(int_pts)):
                li = np.prod([
                    (val - int_pts[j]) / (int_pts[i] - int_pts[j])
                    for j in range(len(int_pts)) if j != i
                ])
                L.append(f_val[i] * li)
            output.append(sum(L))

        return np.array(output)


class FirstBarycentricLagrange(Interpolator):
    weights: npt.NDArray

    def fit(self):
    # Precompute barycentric weights
        n = len(self.nodes)
        self.weights = np.array([
            1 / np.prod([self.nodes[i] - self.nodes[j] for j in range(n) if j != i])
        for i in range(n)
    ])

    def evaluate(self, x: npt.NDArray) -> npt.NDArray:
        f_val = self.values
        nodes = self.nodes
        w = self.weights
        output = []
    
        for val in x:
            if val in nodes:
                # Handle exact match to avoid division by zero
                idx = np.where(nodes == val)[0][0]
                output.append(f_val[idx])
                continue
            
            numer = 0
            denom = 0
            for j in range(len(nodes)):
                temp = w[j] / (val - nodes[j])
                numer += temp * f_val[j]
                denom += temp
            output.append(numer / denom)
    
        return np.array(output)
    